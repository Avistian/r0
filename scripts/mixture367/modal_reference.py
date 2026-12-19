"""One bounded A100 capacity probe of the synthetic-only TabICL transformer."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import uuid
from decimal import Decimal
from functools import partial
from pathlib import Path

from . import (
    context_probe,
    context_training,
    modal_probe,
    probe_provider,
    reference_resume,
    replacement,
    typed_remote,
)
from .reference_staging import stage as stage

ROOT = modal_probe.ROOT
WORKER_SECONDS = 1800
V2_SEEDS = {"v2-896-a": 36701, "v2-896-b": 36702}
LONGER = {"v2-2500-a": "v2-896-a", "v2-2500-b": "v2-896-b"}
WINDOWS = {
    f"v2-{name}-{letter}": (f"v2-2500-{letter}", mixture)
    for letter in ("a", "b")
    for name, mixture in (
        ("10000", ",".join(modal_probe.ARMS)),
        ("native45", "native=9,history=5,nine-wide=5,equal-weight"),
        ("history-nine", "history,nine-wide"),
    )
}
TREATMENTS = {
    f"v2-{name}-{letter}": (f"v2-2500-{letter}", changes)
    for letter in ("a", "b")
    for name, changes in (
        ("binary", dict(target_policy="binary-v1")),
        ("categorical", dict(observation="discrete-v1")),
        ("combined", dict(target_policy="binary-v1", observation="discrete-v1")),
    )
}
PASSES = {**context_training.CONDITIONS, **replacement.CONDITIONS}
CONDITIONS = (
    "nominal-v1",
    "equivariant-pairs",
    "relative",
    "paper-stage1",
    *V2_SEEDS,
    *LONGER,
    *TREATMENTS,
    *WINDOWS,
    *(typed_remote.BASES if typed_remote.PINS else ()),
    *(
        key
        for key, (base, _) in PASSES.items()
        if base in typed_remote.BASES and (key in context_training.CONDITIONS or replacement.BUNDLE)
    ),
)


def spec(condition="nominal-v1"):
    from .tabicl_reference import recipe

    if condition not in CONDITIONS:
        raise ValueError("unexpected transformer probe condition")
    if condition in PASSES:
        base, policy = PASSES[condition]
        familiar = context_training.recipe(spec(base), policy)
        return replacement.recipe(familiar) if condition in replacement.CONDITIONS else familiar
    if condition in typed_remote.BASES:
        return typed_remote.recipe(spec(typed_remote.BASES[condition]), condition)
    if condition in WINDOWS:
        base, mixture = WINDOWS[condition]
        settings = spec(base)
        del settings["snapshot_step"]
        return dict(
            settings,
            mixture=mixture,
            steps=10000,
            interval=500,
            segment_steps=2500,
            table_batch_columns=256,
            support_screen="windows-v1",
        )
    if condition in TREATMENTS:
        baseline, changes = TREATMENTS[condition]
        return dict(spec(baseline), **changes)
    if condition in LONGER:
        return dict(
            spec(LONGER[condition]),
            steps=2500,
            interval=250,
            precision="bf16",
            checkpoint_above=96,
            optimizer="muon-v2-fp32",
            snapshot_step=896,
        )
    if condition in V2_SEEDS:
        return dict(
            spec("paper-stage1"),
            steps=896,
            interval=128,
            seed=V2_SEEDS[condition],
            optimizer="muon-v2",
            loss_recipe="v2",
        )
    arms = ",".join(modal_probe.ARMS)
    if condition == "paper-stage1":
        settings = recipe(arms, 36701, schedule_version=4)
        del settings["context_stage"]
        return dict(
            settings,
            context=768,
            queries=256,
            profile="paper",
            v2_layout=True,
            init="default",
            separate_tasks=True,
            validation_mix="balanced-v1",
            lr=0.0008,
            optimizer="muon",
            gradient_clip=10.0,
            lr_schedule="cosine",
            precision="fp32",
            checkpoint_activations=True,
            steps=200,
            interval=50,
        )
    if condition == "nominal-v1":
        settings = recipe(arms, 36701, condition)
    else:
        settings = recipe(arms, 36701, encoding=condition, schedule_version=4)
    del settings["context_stage"]
    return dict(
        settings, context=3072, queries=1024, checkpoint_activations=True, steps=200, interval=50
    )


def checked_settings(audit):
    requested = json.dumps(audit["spec"], sort_keys=True)
    for condition in CONDITIONS:
        if (condition in PASSES) != ("context_policy" in audit["spec"]):
            continue
        settings = spec(condition)
        if requested == json.dumps(settings, sort_keys=True):
            return settings
    raise ValueError("unexpected transformer probe settings")


def exposure(settings):
    steps = settings["steps"]
    tables = steps * settings["batch"]
    return dict(steps=steps, tables=tables, query_targets=tables * settings["queries"])


def preflight(pool, condition="nominal-v1", *, start_from=None, ledger=None):
    from collections import Counter

    from . import mixture_schedule as schedules
    from . import training_windows
    from .nominal import training_view
    from .tabicl_reference import coverage, summarize
    from .tabicl_train import sample

    settings = spec(condition)
    if "context_policy" in settings:
        if not start_from or not ledger:
            raise ValueError("the context preflight requires --start-from and --ledger")
        return context_probe.preflight(pool, settings, start_from, ledger)
    plan = schedules.manifest(pool, settings, progress=True)
    graph = condition in typed_remote.BASES
    windows = condition in WINDOWS or graph
    summary = typed_remote.summary(plan, settings) if graph else summarize(plan, settings)
    # Verify the full query vocabulary and every actual payload before reserving a GPU.
    counts = Counter()
    rows = plan["training"]
    if windows:
        examples = training_windows.preflight(rows, pool, settings, sample)
    else:
        examples = (
            (i, *sample(pool, r, settings["context"], settings["queries"]))
            for i, r in enumerate(rows)
        )
    for i, (position, view, labels) in enumerate(examples, 1):
        if condition in TREATMENTS or windows:
            view, labels = training_view(view, labels, position, settings)
            if view.classes and set(labels) - set(view.classes):
                raise ValueError("training target outside generated vocabulary")
            coverage(counts, view)
        if i % 1000 == 0:
            print(f"stage=preflight verified={i} training views", file=sys.stderr, flush=True)
    for r in plan["validation"] + plan.get("balanced_validation", []):
        sample(pool, r, settings["context"], settings["queries"])
    result = dict(schedule=plan, schedule_sha256=summary["schedule_sha256"], spec=settings)
    if windows:
        result["distinct_training_tables"] = summary["distinct_training_tables"]
    if counts:
        result["training_views"] = dict(counts)
    return result


def plan_run(audit, revision, execute):
    settings = checked_settings(audit)
    start = audit.get("continuation", {}).get("step", 0)
    span = reference_resume.segment(settings, start) if "segment_steps" in settings else None
    if (
        (span or "context_policy" in settings)
        and "continuation" in audit
        and audit["continuation"].get("revision") != revision
    ):
        raise ValueError("use the parent revision for every segment of this training run")
    timeout = 2100
    billed = timeout + modal_probe.STARTUP + modal_probe.COOLDOWN
    # Allow for up to 1 GiB of egress and one month of storage for the two large models.
    artifacts = Decimal("0.13" if settings["profile"] == "paper" else "0.01")
    cost = billed * (modal_probe.GPU + 4 * modal_probe.CORE + 16 * modal_probe.RAM) + artifacts
    report = json.dumps(audit, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(report).hexdigest()
    cmd = shlex.join(["python", "-m", "mixture367.modal_reference", "--worker", digest])
    inputs = (
        typed_remote.plan_inputs(audit)
        if "graph_index" in settings
        else dict(read_only={f"r0-367-pool-{a}": f"/mnt/s1/{a}" for a in modal_probe.ARMS})
    )
    return dict(
        mode="EXECUTE_REQUESTED" if execute else "DRY_RUN",
        builder="2025.06",
        arm="tabicl-mixed",
        app="r0-367-tabicl-probe",
        environment="r0-367",
        probe=True,
        diagnostic_only=True,
        updates=span["end_step"] - start if span else settings["steps"],
        **({"segment": span} if span else {}),
        **(
            {"distinct_training_tables": audit["distinct_training_tables"]}
            if "distinct_training_tables" in audit
            else {}
        ),
        batch=settings["batch"],
        seconds=WORKER_SECONDS,
        revision=revision,
        seed=settings["seed"],
        spec=audit["spec"],
        gpu="A100-80GB",
        cores=4,
        memory_mib=16384,
        timeout=timeout,
        startup_timeout=modal_probe.STARTUP,
        scaledown_window=modal_probe.COOLDOWN,
        **inputs,
        evidence_volume="r0-367-evidence",
        benchmark_timeout=None,
        artifact_reserve_usd=str(artifacts),
        modeled_usd=str(cost),
        pricing="https://modal.com/pricing",
        publications=audit["schedule"]["publications"],
        schedule_sha256=audit["schedule_sha256"],
        audit_sha256=digest,
        commands=[cmd],
        **({"training_views": audit["training_views"]} if "training_views" in audit else {}),
        **({"continuation": audit["continuation"]} if "continuation" in audit else {}),
    ), report


def personal_account(workspace):
    """Check the operator's explicit workspace binding without logging any CLI output."""
    result = subprocess.run(
        [sys.executable, "-m", "modal", "token", "info"],
        capture_output=True,
        text=True,
        env=dict(os.environ, NO_COLOR="1", COLUMNS="512"),
        timeout=30,
    )

    def matches(key):
        return re.findall(rf"^{key}: (\S+)", result.stdout, re.MULTILINE) == [workspace]

    if result.returncode or not matches("Workspace") or not matches("User"):
        raise ValueError("expected the explicitly selected personal workspace and user")


def worker(expected):
    import signal
    import time

    import torch

    from . import mixture_schedule as schedules
    from . import tabicl_specialists, tabicl_train, training_attempt
    from .pilot_metrics import memory_fields

    raw = Path("audit.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("wrong preflight")
    audit = json.loads(raw)
    settings = checked_settings(audit)
    if audit["schedule_sha256"] != schedules.digest(audit["schedule"]):
        raise ValueError("unexpected transformer probe")

    def expired(signum, frame):
        raise TimeoutError(f"transformer probe reached its {WORKER_SECONDS} second budget")

    signal.signal(signal.SIGALRM, expired)
    deadline = time.monotonic() + WORKER_SECONDS
    signal.alarm(WORKER_SECONDS)
    torch.set_num_threads(1)
    pool = Path("staged")
    out = Path("run")
    started = time.monotonic()
    start_step = (
        reference_resume.restore(Path("/evidence"), out, audit) if "continuation" in audit else 0
    )
    skipped = start_step * settings["batch"]
    end = settings["steps"]
    if "segment_steps" in settings:
        end = reference_resume.segment(settings, start_step)["end_step"]
        print(
            f"stage=training segment={start_step + 1}-{end} total={settings['steps']}", flush=True
        )
    partial = end < settings["steps"]
    if "graph_index" in settings:
        typed_remote.stage(pool, audit)
    else:
        stage(Path("/mnt/s1"), pool, audit["schedule"], skip_tables=skipped)
    ready = time.monotonic()
    print(f"stage=staging seconds={ready - started:.3f} {memory_fields(16)}", flush=True)
    # A fresh run reconstructs the plan from staged data. A continuation verifies
    # the parent plan and loads its model, optimizer and history together.
    guard = {}
    if "context_policy" in settings:
        guard["initial"] = context_probe.initial(Path("/evidence"), audit)
        guard["attempt_metrics"] = context_probe.attempt_timer(
            started, ready, start_step, time.monotonic, torch.cuda
        )
    if "graph_index" in settings:
        guard["before_interval"] = typed_remote.interval_guard(
            deadline, time.monotonic, export_start=end - settings["interval"]
        )
    try:
        net = tabicl_train.run(
            pool,
            out,
            settings,
            device="cuda",
            resume=bool(start_step),
            stop=end if partial else None,
            expected_schedule=audit["schedule"],
            defer_boundary=True,
            **guard,
        )
    except typed_remote.SegmentPause:
        signal.alarm(0)
        if "attempt_metrics" in guard:
            last = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
            pause = dict(guard["attempt_metrics"](), stop_step=last["step"])
            training_attempt.atomic(out / "pause.json", pause)
            print("stage=pause", json.dumps(pause), flush=True)
        print("stage=training paused retaining checkpoint before timeout", flush=True)
        return
    if partial:
        tabicl_specialists.export(out, settings, net)
    torch.cuda.synchronize()
    finished = time.monotonic()
    signal.alarm(0)
    elapsed = finished - ready
    completed = exposure(dict(settings, steps=end))
    result = dict(
        status="SEGMENT_COMPLETE" if partial else "MEASURED",
        diagnostic_only=True,
        **completed,
        seconds=elapsed,
        staging_seconds=ready - started,
        start_step=start_step,
        measured_tables=completed["tables"] - skipped,
        tables_per_second=(completed["tables"] - skipped) / elapsed,
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        schedule_sha256=audit["schedule_sha256"],
        fingerprint=tabicl_train.model.weight_fingerprint(net),
        spec=settings,
    )
    training_attempt.complete(out, result)
    print(f"stage=measurement {json.dumps(result)} {memory_fields(16)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--condition", choices=CONDITIONS, default="nominal-v1")
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--typed-archive", type=Path, help="Pinned synthetic graph bundle only")
    parser.add_argument(
        "--link-readonly-archive",
        action="store_true",
        help="Lease a private link to an owned 0400 Linux archive on the scratch filesystem",
    )
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="Interrupted probe directory with verified local evidence",
    )
    parser.add_argument("--ledger", type=Path, help="Existing shared #367 reservation ledger")
    parser.add_argument(
        "--context-dry-runs", type=Path, help="Directory with the four context dry run JSON files"
    )
    parser.add_argument(
        "--start-from", type=Path, help="completed 10,000-update draw for the paired context study"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--spent-usd")
    parser.add_argument(
        "--cumulative-limit-usd",
        type=int,
        choices=(65, 150, 200, 250),
        default=65,
        help="Authorized #367 cumulative ceiling for transformer probes (default 65 USD)",
    )
    parser.add_argument(
        "--personal-workspace", help="Explicitly authorized personal account and workspace"
    )
    parser.add_argument(
        "--completed-new",
        type=Path,
        nargs="+",
        metavar="TERMINAL_RUN",
        help="Completed earlier conditions in the new-table study",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute-paid-run", action="store_true")
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker)
        return
    if bool(args.pool) == bool(args.continue_from):
        parser.error("supply exactly one of --pool and --continue-from")
    base, _ = PASSES.get(args.condition, (None, None))
    if bool(args.start_from) != bool(base and args.pool) or (args.start_from and not args.ledger):
        raise ValueError("--start-from and --ledger are required only to start a context study")
    if bool(args.context_dry_runs) != bool(base and args.execute_paid_run):
        raise ValueError("--context-dry-runs is required only for a paid context run")
    if args.continue_from and not args.ledger:
        parser.error("--continue-from requires the shared --ledger")
    if args.link_readonly_archive:
        typed_remote.check_readonly(args.typed_archive)
    key = args.condition if args.condition in replacement.CONDITIONS else base or args.condition
    typed_remote.check(key, args.typed_archive)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    audit = (
        reference_resume.prepare(args.continue_from, args.ledger, spec(args.condition))
        if args.continue_from
        else preflight(args.pool, args.condition, start_from=args.start_from, ledger=args.ledger)
    )
    plan, raw = plan_run(audit, revision, args.execute_paid_run)
    if args.link_readonly_archive:
        plan["linked_readonly_archive"] = True
    plan["cumulative_limit_usd"] = args.cumulative_limit_usd
    if args.context_dry_runs:
        plan["context_checks"] = context_probe.paired_dry_runs(args.context_dry_runs, plan, spec)
    replacement.verify_completed(args, plan)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute_paid_run:
        return
    if os.environ.get("I_APPROVED_PAID_RUN") != "yes":
        raise ValueError("I_APPROVED_PAID_RUN=yes required")
    if not args.ledger or not args.ledger.is_file() or not args.ledger.stat().st_size:
        raise ValueError("expected existing #367 reservations")
    modal_probe.check_budget(args, plan)
    if args.personal_workspace:
        personal_account(args.personal_workspace)
    elif probe_provider.service_user() != "r0-367-run":
        raise ValueError("expected the r0-367-run service user")
    plan["evidence_key"] = uuid.uuid4().hex
    reserve = partial(modal_probe.reserve, args, plan, ledger=args.ledger)
    # This workspace defaults to an image builder retired by the installed client.
    # Limit the override to this submission and leave operator configuration untouched.
    previous = os.environ.get("MODAL_IMAGE_BUILDER_VERSION")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = plan["builder"]
    try:
        probe_provider.submit(
            plan,
            raw,
            args.out,
            typed_archive=args.typed_archive,
            reserve=reserve,
            link_readonly=args.link_readonly_archive,
        )
    finally:
        if previous is None:
            os.environ.pop("MODAL_IMAGE_BUILDER_VERSION", None)
        else:
            os.environ["MODAL_IMAGE_BUILDER_VERSION"] = previous


if __name__ == "__main__":
    main()
