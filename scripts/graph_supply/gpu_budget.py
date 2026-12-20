"""Bound single-A100 probes separately from CPU trials and training runs."""

import fcntl
import json
import os
from datetime import UTC, datetime
from decimal import Decimal

from . import budget, campaign
from .modal_cpu import child_environment

LEDGER = "graph-supply-a100-reservations.jsonl"
MAXIMUM = Decimal("325")
ADDITIONAL = Decimal("75")


# CPU count, wall deadline, independent inventory and proposal namespace.
# The first three trials reuse the addresses of packed24 with a new scheduler.
STREAM = {
    "streamL": (64, 640, "L", 36741, 80_100_000),
    "streamC": (64, 640, "C", 36741, 80_100_000),
    "streamD": (64, 640, "D", 36741, 80_100_000),
    "streamC2": (64, 640, "C", 36742, 110_100_000),
    # New, longer confirmations keep every input and measure startup as well as steady use.
    "holdC": (64, 640, "C", 36743, 240_100_000),
    "holdC2": (64, 640, "C", 36744, campaign.start(49_960_000)),
    # Fresh schedules under a 64 GiB hard container cap. Keep worker counts unchanged.
    "ramC": (64, 680, "C", 36745, campaign.start(0)),
    "ramC2": (64, 680, "C", 36746, campaign.start(40_000)),
    "ramC3": (64, 680, "C", 36747, campaign.start(80_000)),
    "contextA": (64, 680, "C1024", 36748, campaign.start(120_000)),
    "contextA2": (64, 680, "C1024", 36749, campaign.start(160_000)),
    "streamD2": (64, 640, "D", 36742, 110_100_000),
}


# Two connected windows, at most 48 GiB of host RAM. The diagnostic
# resources include the learner and dispatch threads on the same host.
SCHEDULE = {"scheduleA": (54, 600), "scheduleB": (20, 960), "scheduleC": (16, 1290)}
CHAINS = ("linked", "masked", *SCHEDULE)
COMPACT_HOST = ("ramC", "ramC2", "ramC3", "contextA", "contextA2")

LONG = {
    "long25": dict(workers=16, cap=25000, recipe="C", offset=151_100_000, count=2400),
    "long60": dict(workers=12, cap=60000, recipe="C", offset=161_100_000, count=1200),
}


def optimizer(phase):
    """Optimizer declared in the A100 receipt for this measurement."""
    fused = (
        "sweep",
        "feeder",
        "gate",
        *CHAINS,
        "law",
        "regional",
        "packed24",
        "queries",
        "candidate",
        *STREAM,
        *LONG,
    )
    return "adamw-fused" if phase in fused else "muon-v2-fp32"


def resources(phase):
    # The resident case pays for only eight cores. The mixed live test uses one
    # container for the learner and *all* producers.
    if phase in (
        "resident",
        "stages",
        "operators",
        "storage",
        "sizes",
        "batch4",
        "batch25",
        "batch60",
    ):
        cpu, memory, seconds = 8, 32768, 720
    elif phase == "linked":
        cpu, memory, seconds = 56, 49152, 240
    elif phase == "masked":
        cpu, memory, seconds = 48, 49152, 640
    elif phase in SCHEDULE:
        cpu, seconds = SCHEDULE[phase]
        memory = 49152
    elif phase in STREAM:
        cpu, seconds, *_ = STREAM[phase]
        memory = cpu * (1024 if phase in COMPACT_HOST else 2048)
    elif phase in ("queries", "candidate"):
        cpu, memory, seconds = 8, 32768, 1220
    elif phase == "regional":
        cpu, memory, seconds = 8, 32768, 1020
    elif phase == "law":
        cpu, memory, seconds = 8, 32768, 640
    elif phase == "gate":
        cpu, memory, seconds = 16, 32768, 1380
    elif phase == "sweep":
        cpu, memory, seconds = 8, 32768, 1050
    elif phase in ("feeder", "packed24", *LONG):
        cpu, memory, seconds = 24, 49152, 1160
    elif phase in ("lengths", "coverage"):
        cpu, memory, seconds = 8, 32768, 1470
    elif phase in ("live", "live25", "live60", "mixed4", "mixed25", "mixed60", "flex4", "reuse4"):
        cpu, memory, seconds = 64, 131072, 580
    elif phase in ("variable16", "variable24", "variable32", "shared24"):
        cpu, seconds = {
            "variable16": (16, 1350),
            "variable24": (24, 1080),
            "variable32": (32, 1000),
            "shared24": (24, 1080),
        }[phase]
        memory = cpu * 2048
    elif phase in ("ramp4", "tail4", "exact4", "rates4"):
        cpu, memory, seconds = 64, 131072, 640
    else:
        raise ValueError("unrecognized A100 phase")
    return dict(
        cpu=(cpu, cpu),
        memory=(memory, memory),
        gpu="A100-80GB",
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        retries=0,
        timeout=seconds,
        startup_timeout=180,
        scaledown_window=2,
        single_use_containers=True,
        block_network=True,
    )


def maximum_usd(phase):
    opts = resources(phase)
    seconds = opts["timeout"] + opts["startup_timeout"] + opts["scaledown_window"] + 60
    rate = (
        Decimal("0.000747")
        + Decimal("0.0000131") * opts["cpu"][1]
        + Decimal("0.00000222") * (opts["memory"][1] // 1024)
    )
    cost = rate * seconds + Decimal("0.32")
    if cost >= 2:
        raise ValueError("single measurement cap exceeded")
    return cost


def environment(*, compile_graphs=False):
    env = child_environment({})
    del env["CUDA_VISIBLE_DEVICES"]  # Respect the allocation from the runtime.
    if compile_graphs:
        env.update(TORCHINDUCTOR_COMPILE_THREADS="3")
    return dict(env, TRITON_DEFAULT_FP_FUSION="1", PYTORCH_ALLOC_CONF="expandable_segments:True")


def _prior(training, cpu):
    last = [json.loads(line) for line in training][-1]
    if last["cumulative_limit_usd"] != int(budget.MAXIMUM):
        raise ValueError("unrecognized training cap")
    total = Decimal(last["reserved_total_usd"])
    rows = [json.loads(line) for line in cpu]
    if not rows or not total.is_finite() or total <= 0:
        raise ValueError("missing prior reservations")
    base = total
    for row in rows:
        cost = budget.maximum_usd(row["phase"])
        total += cost
        if (
            Decimal(row["prior_usd"]) != base
            or Decimal(row["usd"]) != cost
            or Decimal(row["gross_usd"]) != total
            or total > budget.MAXIMUM
        ):
            raise ValueError("unrecognized prior CPU reservation")
    return total


def reserve(prior, phase, revision, digest):
    """Lock in creation order. Never write the two pre-existing ledgers."""
    cost = maximum_usd(phase)
    prior = prior.resolve(strict=True)
    if prior.name in (LEDGER, budget.LEDGER):
        raise ValueError("wrong prior ledger")
    cpu = prior.with_name(budget.LEDGER)
    path = prior.with_name(LEDGER)
    if cpu.is_symlink() or path.is_symlink():
        raise ValueError("symlinked prior or GPU ledger")
    with prior.open("r") as training, cpu.open("r") as supply, path.open("a+") as stream:
        fcntl.flock(training, fcntl.LOCK_SH)
        fcntl.flock(supply, fcntl.LOCK_SH)
        fcntl.flock(stream, fcntl.LOCK_EX)
        previous = _prior(training, supply)
        stream.seek(0)
        used = Decimal(0)
        for line in stream:
            row = json.loads(line)
            charge = maximum_usd(row["phase"])
            used += charge
            if (
                Decimal(row["usd"]) != charge
                or Decimal(row["gpu_total_usd"]) != used
                or Decimal(row["gross_usd"]) != previous + used
            ):
                raise ValueError("unrecognized prior GPU reservation")
        used += cost
        if used > ADDITIONAL or previous + used > MAXIMUM:
            raise ValueError("A100 reservation cap exceeded")
        record = dict(
            utc=datetime.now(UTC).isoformat(),
            phase=phase,
            revision=revision,
            payload_sha256=digest,
            prior_usd=str(previous),
            usd=str(cost),
            gpu_total_usd=str(used),
            gross_usd=str(previous + used),
            resources=resources(phase),
        )
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        return record
