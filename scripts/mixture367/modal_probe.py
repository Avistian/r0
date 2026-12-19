"""Plan #367 locally. An explicitly approved service user can submit one bounded run."""

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import uuid
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / "docs/verification/issue367/assembly/supply/pins.json"
LEDGER = ROOT / "outputs/issue367-paid-reservations.jsonl"
ARMS = ("native", "history", "nine-wide", "equal-weight")
GPU, CORE, RAM = map(Decimal, ("0.000747", "0.0000131", "0.00000222"))
MEMORY_GIB = 16
STARTUP = 120
COOLDOWN = 2


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute-paid-run", action="store_true")
    parser.add_argument("--pool", type=Path, help="Local directory containing published.json")
    parser.add_argument("--audit", type=Path, help="Local packing audit result.json")
    parser.add_argument("--audit-sha256")
    parser.add_argument("--out", type=Path, help="Fresh local evidence directory")
    parser.add_argument("--arm", choices=ARMS, default="native")
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument("--s2", action="store_true")
    parser.add_argument("--s2-sha256", help="Separate approved seed 36702 publication digest")
    parser.add_argument("--batch", type=int, choices=(4, 8), default=4)
    parser.add_argument("--diagnostic-batch8", action="store_true")
    parser.add_argument("--cores", type=int, default=4, help="Physical CPU cores")
    parser.add_argument("--seconds", type=int, help="Full run training budget, default 7200")
    parser.add_argument("--spent-usd", help="Observed cumulative project spend before this run")
    return parser.parse_args(argv)


def commands(plan):
    lines = []
    if plan["probe"]:
        lines.append(
            [
                "python",
                "scripts/bench_a100_mfu.py",
                "--out",
                "mfu.jsonl",
                "--eager",
                "--checkpoint",
                "--scale",
                "small",
            ]
        )
    code = (
        "from pathlib import Path; from mixture367 import pilot; "
        "pilot.operator_run(Path('/mnt/input/pool'), "
        f"{plan['publication']!r}, Path('run'), audit_file=Path('audit.json'), "
        f"audit_sha256={plan['audit_sha256']!r}, probe={plan['probe']}, "
        f"batch={plan['batch']}, log_every=10, seconds={plan['seconds']}, "
        f"memory_gib={MEMORY_GIB})"
    )
    lines.append(["python", "-c", code])
    return lines


def plan_run(args):
    probe = not args.full_run
    seconds = (1800 if probe else 7200) if args.seconds is None else args.seconds
    if args.s2:
        if probe or not re.fullmatch("[0-9a-f]{64}", args.s2_sha256 or ""):
            raise ValueError("S2 requires a full run and separate publication SHA-256")
    elif args.s2_sha256 is not None:
        raise ValueError("unexpected S2 pin")
    if probe and args.arm != "native":
        raise ValueError("only native can run the probe")
    if (args.batch == 8) != args.diagnostic_batch8 or args.diagnostic_batch8 and not probe:
        raise ValueError("batch 8 requires a separate --diagnostic-batch8 probe")
    if not 1 <= args.cores <= 32:
        raise ValueError("cores must be between 1 and 32")
    if probe and seconds != 1800 or not 1 <= seconds <= 24 * 3600 - 300:
        raise ValueError("invalid training seconds for this phase")
    # Charge the entire lease, including setup, optional MFU sweep, upload and idle window.
    timeout = seconds + 300
    billed = timeout + STARTUP + COOLDOWN
    cost = billed * (GPU + args.cores * CORE + MEMORY_GIB * RAM)
    pool = "r0-367-pool-" + args.arm + ("-s2" if args.s2 else "")
    publication = args.s2_sha256 if args.s2 else json.loads(PINS.read_bytes())[args.arm]
    plan = dict(
        mode="EXECUTE_REQUESTED" if args.execute_paid_run else "DRY_RUN",
        app="r0-367-probe",
        environment="r0-367",
        arm=args.arm,
        seed=36702 if args.s2 else 36701,
        probe=probe,
        updates=200 if probe else 2500,
        seconds=seconds,
        batch=args.batch,
        gpu="A100-80GB",
        cores=args.cores,
        memory_mib=MEMORY_GIB * 1024,
        timeout=timeout,
        benchmark_timeout=180 if probe else None,
        startup_timeout=STARTUP,
        scaledown_window=COOLDOWN,
        read_only={pool: "/mnt/input", "r0-tabarena-v01": "/mnt/panel"},
        evidence_volume="r0-367-evidence",
        publication=publication,
        audit_sha256=args.audit_sha256 or "<audit-sha256>",
        modeled_usd=str(cost),
        pricing="https://modal.com/pricing",
        extra_cpu_usd={str(i): format(i * CORE * billed, "f") for i in (0, 8, 16)},
    )
    if args.diagnostic_batch8:
        plan["diagnostic_batch8_usd"] = str(cost)
    plan["commands"] = [shlex.join(cmd) for cmd in commands(plan)]
    return plan


def approvals(args, plan, env):
    for name in (
        "I_APPROVED_PAID_RUN",
        *(["I_APPROVED_ARM_RUNS"] if args.full_run else []),
        *(["I_APPROVED_S2"] if args.s2 else []),
    ):
        if env.get(name) != "yes":
            raise ValueError(f"{name}=yes required")
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if not env.get(name):
            raise ValueError(f"{name} required")
    check_budget(args, plan)


def cumulative_limit(plan):
    """Only the transformer probe can use an explicitly raised ceiling."""
    limit = plan.get("cumulative_limit_usd", 65)
    if limit == 65:
        return 65
    if (
        limit in (150, 200, 250)
        and plan.get("app") == "r0-367-tabicl-probe"
        and plan.get("diagnostic_only") is True
        and plan.get("probe") is True
    ):
        return limit
    raise ValueError("unexpected #367 cumulative limit")


def check_budget(args, plan):
    if not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,12})?", args.spent_usd or ""):
        raise ValueError("supply cumulative observed --spent-usd")
    estimate = Decimal(plan["modeled_usd"])
    if plan["probe"] and estimate >= 2:
        raise ValueError("verify must cost less than 2 USD")
    limit = cumulative_limit(plan)
    if Decimal(args.spent_usd) + estimate > limit:
        raise ValueError(f"{limit} USD cumulative cap exceeded")
    if args.out is None or args.out.exists() or args.out.is_symlink():
        raise ValueError("provide a fresh --out directory")


def validate_evidence(args, plan):
    if not (args.pool and args.audit and args.audit_sha256):
        raise ValueError("supply --pool, --audit and --audit-sha256")
    if __package__:
        from . import pilot
    else:
        import pilot
    publication = pilot.validate(args.pool, plan["publication"])
    if (publication["arm"], publication["seed"]) != (args.arm, plan["seed"]):
        raise ValueError("wrong publication arm or seed")
    raw = args.audit.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.audit_sha256:
        raise ValueError("audit digest mismatch")
    report = json.loads(raw)
    widths = report.get("widths", {})
    if (
        report.get("status") != "PACKED"
        or report.get("arm") != args.arm
        or report.get("publication") != plan["publication"]
        or report.get("launch_authorized") is not False
        or not isinstance(widths, dict)
        or any(not 1 <= int(k) <= 512 or type(v) is not int or v < 1 for k, v in widths.items())
        or sum(widths.values()) != 10_000
    ):
        raise ValueError("packing audit does not match the pinned pool")
    return raw


def reserve(args, plan, *, ledger=None):
    """Make a conservative reservation before submission. Never refund a failed call."""
    import fcntl

    limit = cumulative_limit(plan)
    ledger = LEDGER if ledger is None else ledger
    new = "training_bank" in plan or "training_bank" in (plan.get("spec") or {})
    if not new:
        ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("r+" if new else "a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if new:
            from . import replacement

            replacement.verify_ledger(stream)
        stream.seek(0)
        reserved = Decimal(0)
        entries = []
        for line in stream:
            entry = json.loads(line)
            entries.append(entry)
            spent = Decimal(entry["spent_usd"])
            cost = Decimal(entry["modeled_usd"])
            ceiling = cumulative_limit(entry)
            if not (0 <= spent <= ceiling and 0 < cost <= ceiling):
                raise ValueError("invalid reservation ledger")
            reserved = max(reserved, spent) + cost
            if "reserved_total_usd" in entry and Decimal(entry["reserved_total_usd"]) != reserved:
                raise ValueError("inconsistent reservation ledger")
        before = max(reserved, Decimal(args.spent_usd))
        total = before + Decimal(plan["modeled_usd"])
        if total > limit:
            raise ValueError(f"{limit} USD cumulative reservation exceeded")
        if plan.get("app") == "r0-367-tabicl-probe":
            from . import reference_reservation

            reference_reservation.check(args.out, plan, entries, before, limit)
        args.out.mkdir(parents=True)
        record = dict(plan, spent_usd=args.spent_usd, reserved_total_usd=str(total))
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        (args.out / "submission.json").write_text(json.dumps(record, indent=2))


def main(argv=None, *, env=None, provider=None):
    args = arguments(argv)
    plan = plan_run(args)
    if args.execute_paid_run:
        approvals(args, plan, os.environ if provider is None else env)
    if not args.execute_paid_run:
        if args.pool or args.audit or args.audit_sha256:
            validate_evidence(args, plan)
        print(json.dumps(plan, indent=2))
        return 0
    audit = validate_evidence(args, plan)
    if provider is None:
        if __package__:
            from . import probe_provider as provider
        else:
            import probe_provider as provider
    if provider.service_user() != "r0-367-run":
        raise ValueError("expected the r0-367-run service user")
    plan["evidence_key"] = uuid.uuid4().hex
    reserve(args, plan)
    print(json.dumps(plan, indent=2), flush=True)
    provider.submit(plan, audit, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
