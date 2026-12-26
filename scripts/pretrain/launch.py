"""Prepare or verify one main segment offline. The guarded lane has no main trainer yet."""

import argparse
import json
import tempfile
from decimal import Decimal
from pathlib import Path

import torch
from graph_supply import checkpoint_store, deferred, modal_cpu, on_track, stability
from rehearsal import audit, budget, runtime
from rehearsal import launch as shared

from . import engine, evidence, funding, handoff, metered, plan, prepare, readiness, segments
from .attempts import request, sequence

PAYLOAD = (
    *shared.PAYLOAD,
    *(
        f"scripts/rehearsal/next_run/{name}.py"
        for name in ("__init__", "clock", "schedule", "targets", "retain")
    ),
    *(
        f"scripts/pretrain/{name}.py"
        for name in ("__init__", "plan", "locks", "engine", "inventory", "handoff", "score_guard")
    ),
)


def audit_result(root, record):
    packet = record["packet"]
    job = root / packet["job"]
    stage = root / packet["stage"]
    if json.loads((job / "reservation.json").read_bytes()) != record:
        raise ValueError("different operator reservation")
    status = json.loads((job / "result.json").read_bytes())
    if status["exit_code"] != 0:
        raise stability.Stop("previous job failed")
    latest = checkpoint_store.latest(stage)[1]
    if latest["cursor"] != packet["cursor"] + packet["tables"]:
        raise ValueError("different final cursor")
    handoff = json.loads((job / "handoff.json").read_bytes())
    if handoff["files"]["latest.json"] != on_track.file_digest(stage / "latest.json"):
        raise ValueError("different delivered checkpoint")
    report = audit.verify(job, stage)
    through = packet["first"] + packet["tables"]
    cumulative = readiness.totals(packet["previous_counts"], report, through)
    readiness.display(report, cumulative, packet["campaign"]["total"])
    failures = readiness.performance(report, metered=plan.metered(packet))
    if plan.metered(packet) and report["hardware"]["active_mfu"] < 0.30:
        print("stage=audit mfu_target_pct=30 status=SHORTFALL policy=measured_cost", flush=True)
    on_track._commit(
        job / "audit.json",
        dict(
            **report,
            checkpoint=latest["sha256"],
            reservation_sha256=on_track.file_digest(job / "reservation.json"),
            result_sha256=on_track.file_digest(job / "result.json"),
            cumulative=cumulative,
            performance_failures=failures,
        ),
    )
    if failures:
        raise stability.Stop("production performance failed on " + ", ".join(failures))
    return report, cumulative


def parents(root, recipe, packet):
    stage, cur = packet["stage"], packet["cursor"]
    prior = "ABC"[: "ABC".index(stage) + int(bool(cur))]
    deferred.guard(root / stage)
    if not cur and (root / stage).exists():
        raise ValueError("production stage already exists")
    hashes = [checkpoint_store.latest(root / s)[1]["sha256"] for s in prior]
    approvals = {
        s: deferred.read(root / s, digest) for s, digest in zip(prior, hashes, strict=True)
    }
    packet.update(parents=hashes, approvals=approvals)
    _, parent = runtime.predecessors(root, stage, cur, hashes, recipe=recipe, approvals=approvals)
    packet["parent_bytes"] = parent["journal"]["bytes"] if cur else 0
    return parent


def configure(packet, args):
    """Only the metered operator can supply a segment-specific synthetic policy."""
    if getattr(args, "campaign45", False):
        packet["policy"] = plan.METERED
    spec = getattr(args, "adaptive", None)
    if spec is not None:
        from graph_supply import adaptive

        adaptive.require(packet, spec)
        packet["adaptive"] = spec


def prepare_call(args, work):
    data = prepare.read(args.schedule / "windows.jsonl", args.tables)
    selected = engine.descriptor(args.tables, data)
    spec = engine.Campaign(selected)
    calls = list(segments.partition(data))
    i = args.segment
    revision, source = modal_cpu.packet(work, args.upstream.resolve(), payload=PAYLOAD)

    def attempt(interrupted=None):
        packet = request(
            selected,
            calls,
            i,
            revision,
            source,
            failed=interrupted,
            restart=getattr(args, "restart", None),
        )
        configure(packet, args)
        return packet

    packet = attempt()
    history = funding.history(args.ledgers, packet)
    booked, failed = sequence(
        selected, calls, i, history.rows, root=args.root, retry_of=getattr(args, "retry_of", None)
    )
    if failed is not None:
        packet = attempt(failed)
    job = args.root / packet["job"]
    if job.exists() or job.is_symlink() or any(p.is_symlink() for p in job.parents):
        raise ValueError("job destination already exists")
    call = calls[i]
    packet.update(previous_counts=None, previous_audit=None)
    stage, cur = call["stage"], call["cursor"]
    series = spec.chain(stage, cur, call["windows"])
    if series.total != call["tables"] or not readiness.parity():
        raise ValueError("unverified schedule or generator parity")
    parent = parents(args.root, spec, packet)
    remaining = (metered.reservations if plan.metered(packet) else segments.maximum)(calls[i:])
    allowance = (args.cap_usd if args.cap_usd is not None else funding.LIMIT) - history.total
    print(
        f"stage=preflight phase={stage} segment={i}/{len(calls) - 1} "
        f"processed_tables={call['first']}/{spec.total} next_tables={series.total} "
        f"reserved_usd={history.total:.2f} remaining_reservations_usd={remaining:.2f} "
        f"available_usd={allowance:.2f} fits={remaining <= allowance}",
        flush=True,
    )
    if i and plan.metered(packet) and remaining > allowance:
        raise stability.Stop("main reservations exceed remaining budget")
    if not i:
        _, pair = spec.create("A", spec.inventory("A"), torch.device("cpu"))
        path = work / "initial.pt"
        packet["initial_weights"] = runtime.write_initial(pair, path)
        packet["initial"] = on_track.file_digest(path)
    else:
        last = booked[-1]
        previous = last["packet"]["stage"]
        audit_result_data, counts = audit_result(args.root, last)
        if counts["tables"] != packet["first"]:
            raise ValueError("nonconsecutive training count")
        packet["previous_counts"] = counts
        packet["previous_audit"] = on_track.file_digest(
            args.root / last["packet"]["job"] / "audit.json"
        )
        evidence.require_prefix(args.root, booked, packet)
        if plan.metered(packet):
            remaining = metered.check(args.root, booked, calls, allowance)
        reviewed = deferred.approved(
            parent, packet["parents"][-1], packet["approvals"][previous], final=not cur
        )
        ok = readiness.restore(args.root / previous, spec, previous, parent["cursor"])
        # Gates B and C verify a transition. A applies only the common checks.
        packet["evidence"] = readiness.require(
            stage if not cur else "A",
            audit_result_data,
            reviewed,
            resume=ok,
            price=remaining,
            remaining=allowance,
            metered=plan.metered(packet),
        )
    if failed is not None:
        for key in (
            "parents",
            "approvals",
            "parent_bytes",
            "initial_weights",
            "previous_counts",
            "previous_audit",
        ):
            if packet.get(key) != failed.get(key):
                raise ValueError("interrupted attempt has a different starting checkpoint")
    return packet, history


def execute(args, work):
    packet, history = prepare_call(args, work)
    if args.cap_usd is not None:
        funding.check(packet, history, args.cap_usd)
    on_track._commit(work / "packet.json", packet)
    print(
        f"stage=preflight job={packet['job']} revision={packet['revision']} "
        f"maximum_usd={budget.maximum(packet['cores'], packet['timeout'])} "
        "status=DRY_RUN paid_submission=LOCKED",
        flush=True,
    )
    return 0


def postflight(args, reservation, *, previous=()):
    """Audit even the final call. Only a restored, reviewed final pair can finish."""
    packet = reservation["packet"]
    final = packet["first"] + packet["tables"] == args.tables
    evidence.require_prefix(args.root, previous, packet, replay=final)
    _, counts = audit_result(args.root, reservation)
    stage = args.root / packet["stage"]
    if args.dev_tables is not None:
        # The app context has exited and evidence has been verified locally.
        from rehearsal import dev_metrics, offline_review

        review = dev_metrics.Reviewer(args.dev_tables, threads=args.threads)
        offline_review.run(stage, review)
    if counts["tables"] == args.tables:
        readiness.require_census(counts, args.tables)
        spec = engine.Campaign(packet["campaign"])
        digest = checkpoint_store.latest(stage)[1]["sha256"]
        receipt = deferred.read(stage, digest)
        state = checkpoint_store._load(stage, previous=False)
        ok = packet["stage"] == "C" and readiness.restore(stage, spec, "C", spec.COUNTS[-1])
        readiness.final_review(state, digest, receipt, resume=ok)
        evidence.review_history(packet, receipt, state["step"], complete=True)
        on_track._commit(
            args.root / packet["job"] / "completed.json",
            dict(
                checkpoint=digest,
                counts=counts,
                reserved_usd=reservation["reserved_usd"],
                segments=len(previous) + 1,
                audit_sha256=on_track.file_digest(args.root / packet["job"] / "audit.json"),
            ),
        )
        print(
            f"stage=complete status=REVIEWED processed_tables={counts['tables']}/{args.tables} "
            f"sha256={digest}",
            flush=True,
        )
    return 0


def verify_last(args):
    """Finish locally after a separate CPU review, without starting a worker."""
    data = prepare.read(args.schedule / "windows.jsonl", args.tables)
    selection = engine.descriptor(args.tables, data)
    calls = list(segments.partition(data))
    name = request(selection, calls, args.segment, "", "")["job"]
    if not args.segment and (args.root / (name + "-q2")).is_dir():
        name += "-q2"
    row = json.loads((args.root / name / "reservation.json").read_bytes())
    history = funding.history(args.ledgers, row["packet"])
    booked, _ = sequence(selection, calls, args.segment + 1, history.rows, root=args.root)
    row = booked[-1]
    folder = args.root / row["packet"]["job"]
    if row != json.loads((folder / "reservation.json").read_bytes()):
        raise ValueError("unmatched last reservation")
    if args.evidence_dir is not None:
        result = json.loads((folder / "result.json").read_bytes())
        shared.receive(handoff.Directory(args.evidence_dir), args.root, row["packet"], result)
    return postflight(args, row, previous=booked[:-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, type=int, choices=plan.TOTALS)
    parser.add_argument("--segment", required=True, type=int)
    for name in ("schedule", "root", "ledgers"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--retry-of", help="Preview a fresh attempt after a confirmed interruption")
    parser.add_argument("--evidence-dir", type=Path, help="Local copy of the returned worker files")
    parser.add_argument("--cap-usd", type=Decimal)
    parser.add_argument("--dev-tables", type=Path, help="Local CPU review after the app exits")
    parser.add_argument("--threads", type=int, choices=range(1, 65), default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true", help=argparse.SUPPRESS)
    action.add_argument(
        "--packet-dir", type=Path, help="Keep the private local packet in a fresh directory"
    )
    action.add_argument("--verify", action="store_true", help="Audit the latest call locally")
    args = parser.parse_args(argv)
    if args.submit:
        parser.error("paid submission locked until the guarded lane supports main pretraining")
    if args.cap_usd is not None and (
        not args.cap_usd.is_finite() or not 0 < args.cap_usd <= funding.LIMIT
    ):
        parser.error("invalid main cap")
    if args.verify:
        if args.retry_of:
            parser.error("--retry-of only previews an interrupted attempt")
        return verify_last(args)
    if args.evidence_dir is not None:
        parser.error("--evidence-dir requires --verify")
    if args.dev_tables is not None:
        parser.error("--dev-tables belongs to --verify after training has ended")
    if args.upstream is None:
        parser.error("--upstream is required to prepare training")
    if args.packet_dir is None:
        with tempfile.TemporaryDirectory() as work:
            return execute(args, Path(work))
    folder = args.packet_dir
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return execute(args, folder)


if __name__ == "__main__":
    raise SystemExit(main())
