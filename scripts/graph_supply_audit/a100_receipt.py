"""Verify the immutable A100 allocation and execution evidence."""

import json
import math
from collections import defaultdict
from decimal import Decimal

from graph_supply import a100, gpu_budget, modal_a100

from . import delivery, receipt
from .clocks import check


def packet(root, phase, *, expected_exit=0):
    """Failed work consumes the same allocation and cumulative reservation."""
    info, events, bill = receipt.packet(
        root, phase, gpu_budget, modal_a100.PAYLOAD, expected_exit=expected_exit
    )
    check(bill["resources"] == json.loads(json.dumps(gpu_budget.resources(phase))), "allocation")
    prior = Decimal(bill["prior_usd"])
    gpu = Decimal(bill["gpu_total_usd"])
    check(
        prior >= 0
        and Decimal(bill["usd"]) <= gpu <= gpu_budget.ADDITIONAL
        and prior + gpu == Decimal(bill["gross_usd"]) <= gpu_budget.MAXIMUM,
        "budget",
    )
    return info, events


def load(root):
    phase = json.loads((root / "reservation.json").read_text())["phase"]
    info, events = packet(root, phase)
    groups = defaultdict(list)
    for event in events:
        groups[event["section"]].append(event)
    host = delivery._one(groups, "host")
    hardware = delivery._one(groups, "device")
    limit = gpu_budget.resources(phase)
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
        and hardware["optimizer"] == gpu_budget.optimizer(phase),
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
