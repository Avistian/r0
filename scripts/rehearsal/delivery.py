"""Cross-job checks for the 1M run. Work only with completed local receipts."""

import hashlib
import json
import math
import subprocess
from decimal import Decimal
from pathlib import Path

from graph_supply import checkpoint_store, on_track

from . import audit, budget, launch, plan, runtime


def progress(packets, outputs, *, complete=False):
    """The same number of examples can hide a skipped window and a replay."""
    schedule = list(plan.Layout().windows())
    parents = {}
    total = i = 0
    for p, sha in zip(packets, outputs, strict=True):
        if p["parents"] != list(parents.values()):
            raise ValueError("unexpected parent checkpoint")
        n = p["windows"]
        selected = schedule[i : i + n]
        stage = p["stage"]
        if (
            not 1 <= n == len(selected)
            or any(w.stage != stage for w in selected)
            or selected[0].first != plan.selected(stage)[0].first + p["cursor"]
            or p["tables"] != sum(w.count for w in selected)
            or not sha
            or sha in parents.values()
        ):
            raise ValueError("unexpected continuation")
        parents[stage] = sha
        i += n
        total += p["tables"]
    if complete and (i != len(schedule) or total != 1_000_000):
        raise ValueError("incomplete curriculum")
    return total


def supply(seconds, workers, model, tables):
    """Optimistic sustained service at perfect packing, excluding cold starts and jitter."""
    if not all(math.isfinite(x) and x > 0 for x in (seconds, workers, model, tables)):
        raise ValueError("invalid supply counters")
    available = seconds / workers
    return dict(
        capacity_tps=tables / available,
        learner_tps=tables / model,
        wait_floor=max(0.0, 1 - model / available),
    )


def training_log(ledgers):
    """An appended short check cannot alter the training prefix or count as a window."""
    raw = (ledgers / budget.LEDGER).read_bytes()
    if any("kind" in json.loads(line)["packet"] for line in raw.splitlines()):
        from .next_run import funding

        return funding.history(raw)[0]
    return raw


def sealed(root, ledgers):
    """Recreate all reservations, including attempts with no optimizer updates."""
    reserved = Decimal(0)
    names, apps, calls = set(), set(), set()
    for line in training_log(ledgers).decode().splitlines(keepends=True):
        row = json.loads(line)
        p = row["packet"]
        folder = root / p["job"]
        if (
            not line.endswith("\n")
            or row != budget.record(p, reserved, row["utc"])
            or row != json.loads((folder / "reservation.json").read_bytes())
        ):
            raise ValueError("unverified reservation")
        reserved += Decimal(row["usd"])
        receipt = json.loads((folder / "result.json").read_bytes())
        app = json.loads((folder / "app.json").read_bytes())["id"]
        call = json.loads((folder / "call.json").read_bytes())["id"]
        if (
            app != receipt["app"]
            or call != receipt["call"]
            or app in apps
            or call in calls
            or p["job"] in names
            or reserved > budget.LIMIT
            or not 0 < receipt["seconds"] <= p["timeout"]
        ):
            raise ValueError("inconsistent invocation identity or cost")
        names.add(p["job"])
        apps.add(app)
        calls.add(call)
        for key, sha in receipt["files"].items():
            if Path(key).parts[0] == p["job"] and on_track.file_digest(root / key) != sha:
                raise ValueError("altered private evidence")
        archive = subprocess.check_output(["git", "archive", p["revision"], *launch.PAYLOAD])
        if hashlib.sha256(archive).hexdigest() != p["source"]:
            raise ValueError("source archive not reproduced")
        yield row, receipt


def endpoint(folder, p, receipt):
    """The final publication in this segment must agree with the downloaded stage index."""
    stage = p["stage"]
    root = folder.parent / stage
    local = folder / "events.jsonl"
    if on_track.file_digest(local) != receipt["files"][stage + "/events.jsonl"]:
        raise ValueError("different supervisor and committed journals")
    with local.open("rb") as f, (root / "events.jsonl").open("rb") as final:
        while chunk := f.read(1 << 20):
            if chunk != final.read(len(chunk)):
                raise ValueError("stage lost a prior committed prefix")
    last = json.loads(local.read_bytes().splitlines()[-1])
    if (
        last["section"] != "saved"
        or last["stage"] != stage
        or last["cursor"] != p["cursor"] + p["tables"]
        or last["sha256"] not in receipt["files"].values()
    ):
        raise ValueError("unbound publication")
    return last["sha256"]


def stopped_before_training(folder):
    """Do not silently remove partial work from accounting if a job fails."""
    import gzip

    with (folder / "events.jsonl").open() as f:
        if any(json.loads(line)["section"] in ("update", "saved") for line in f):
            raise ValueError("failed attempt contains learner work")
    with gzip.open(folder / "trace.jsonl.gz") as f:
        if any(json.loads(line)["section"] == "update" for line in f):
            raise ValueError("failed attempt contains input work")


def census(root, records, *, complete):
    """Reconcile the history before spending or publishing conclusions based on it."""
    packets, hashes, active = [], [], {}
    for row, receipt in records:
        p = row["packet"]
        path = root / p["job"]
        if receipt["exit_code"]:
            stopped_before_training(path)
            continue
        sha = endpoint(path, p, receipt)
        active[p["stage"]] = sha
        packets.append(p)
        hashes.append(sha)
    n = progress(packets, hashes, complete=complete)
    if not packets:
        raise ValueError("no learner attempts")
    final = packets[-1]
    stage = final["stage"]
    cursor = final["cursor"] + final["tables"]
    unique, end = runtime.predecessors(root, stage, cursor, list(active.values()))
    if n != len(unique.seen):
        raise ValueError("unexpected content cardinality")
    if cursor == plan.COUNTS["ABC".index(stage)]:
        runtime.reviewed(root / stage, stage, end)
    for s, sha in active.items():
        state = checkpoint_store.latest(root / s)[1]
        if state["sha256"] != sha:
            raise ValueError("final checkpoint did not survive")
    return packets


def recheck(root, packets):
    """A complete audit is slower than the per-job monitoring receipts."""
    seen = set()
    summaries = []
    for p in packets:
        path = root / p["job"]
        actual = audit.verify(path, root / p["stage"], seen=seen)
        if json.loads((path / "audit.json").read_bytes()) != json.loads(json.dumps(actual)):
            raise ValueError("inconsistent local audit")
        summaries.append(actual)
    if len(seen) != sum(p["tables"] for p in packets):
        raise ValueError("incorrect number of distinct generator addresses")
    return summaries
