"""Bind each successful segment to its successor, then replay all returns at completion."""

import json
from itertools import pairwise

from graph_supply import checkpoint_store, deferred, on_track, review_rules, stability
from rehearsal import audit

from . import plan, readiness


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing prior evidence for {path.name}")
    return json.loads(path.read_bytes())


def _returned(job, row, successor):
    path = job / "audit.json"
    if (
        job.is_symlink()
        or _read(job / "reservation.json") != row
        or on_track.file_digest(path) != successor["previous_audit"]
    ):
        raise ValueError("unmatched prior reservation or audit")
    packet = row["packet"]
    report = _read(path)
    result = job / "result.json"
    outcome = _read(result)
    handoff = job / "handoff.json"
    files = _read(handoff)["files"]
    if (
        outcome["exit_code"] != 0
        or report.pop("reservation_sha256") != on_track.file_digest(job / "reservation.json")
        or report.pop("result_sha256") != on_track.file_digest(result)
        or outcome["files"][job.name + "/handoff.json"] != on_track.file_digest(handoff)
        or not any(files.get(f"stage-{i}.pt") == report["checkpoint"] for i in range(4))
        or (report["job"], report["revision"], report["stage"])
        != (job.name, packet["revision"], packet["stage"])
        or report["start"] != packet["cursor"]
        or report["end"] != packet["cursor"] + packet["tables"]
        or report["hardware"]["tables"] != packet["tables"]
    ):
        raise ValueError("different earlier training return")
    if report.pop("performance_failures") or readiness.performance(
        report, metered=plan.metered(packet)
    ):
        raise stability.Stop("prior segment failed performance checks")
    return report


def review_history(packet, receipt, step, *, complete):
    """Every earlier decision must be the exact scored prefix of the verified stage exit."""
    stage = packet["stage"]
    prior = packet["approvals"].get(stage, {}).get("results", [])
    results = receipt["results"]
    # Fast and full at entry, periodic fast scopes, and a full scope only on exit.
    due = 2 + step // review_rules.EVERY + int(complete)
    if len(results) != due or results[: len(prior)] != prior:
        raise ValueError("incomplete or changed development review history")
    previous = packet["approvals"].get(stage, {}).get("confirmations", {})
    if any(receipt.get("confirmations", {}).get(k) != v for k, v in previous.items()):
        raise ValueError("changed earlier full-panel confirmation")


def _approval(folder, checkpoint, *, transfer, replay):
    deferred.guard(folder)
    # Older weights can expire. Each earlier CPU receipt stays in the local archive.
    receipt = _read(deferred.receipt_path(folder, checkpoint))
    expected = "PASS" if transfer else "PARTIAL"
    if receipt["status"] != expected or receipt["checkpoint"] != checkpoint:
        raise ValueError("different prior review")
    if transfer and replay:
        if checkpoint_store.latest(folder)[1]["sha256"] != checkpoint:
            raise ValueError("different prior stage exit")
        verified = deferred.read(folder, checkpoint)
        state = checkpoint_store._load(folder, previous=False)
        deferred.approved(state, checkpoint, verified, final=True)
    return receipt


def require_prefix(root, previous, packet, *, replay=False):
    """Count only successful attempts in schedule order. The ledger still charges every attempt."""
    rows = [*previous, {"packet": packet}]
    first = rows[0]["packet"]
    if (
        first["first"] != 0
        or first.get("previous_counts") is not None
        or first.get("previous_audit") is not None
        or first.get("parents")
        or first.get("approvals")
    ):
        raise ValueError("missing initial training evidence")
    counts = None
    approvals = {}
    step = 0
    for row, following in pairwise(rows):
        current, successor = row["packet"], following["packet"]
        folder = root / current["stage"]
        job = root / current["job"]
        report = _returned(job, row, successor)
        checkpoint = report.pop("checkpoint")
        transfer = current["stage"] != successor["stage"]
        receipt = _approval(folder, checkpoint, transfer=transfer, replay=replay)
        step = (step if current["cursor"] else 0) + sum(report["updates"].values())
        review_history(current, receipt, step, complete=transfer)
        approvals[current["stage"]] = receipt
        saved = report.pop("cumulative")
        if replay:
            measured = audit.verify(job, folder)
            if review_rules.digest(measured) != review_rules.digest(report):
                raise ValueError("prior audit differs from replay")
            report = measured
        counts = readiness.totals(counts, report, successor["first"])
        if (
            counts != saved
            or counts != successor["previous_counts"]
            or successor["approvals"] != approvals
            or successor["parents"] != [a["checkpoint"] for a in approvals.values()]
        ):
            raise ValueError("different cumulative evidence or reviewed parent")
