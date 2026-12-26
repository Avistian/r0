"""Score immutable development requests locally after releasing the training worker."""

import argparse
import json
from pathlib import Path

import torch
from graph_supply import checkpoint_store, deferred, on_track, review_rules, stability

from . import dev_metrics


def snapshot(root, stage, request):
    path = on_track._path(root / "reviews", request["step"])
    if path.parent.is_symlink() or on_track.file_digest(path) != request["sha256"]:
        raise ValueError("changed review snapshot")
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint_store._check_finite(tensors["states"])
    if (
        tensors["stage"] != stage
        or tensors["step"] != request["step"]
        or tensors["weights"] != request["weights"]
        or on_track.fingerprint(tensors["states"]) != request["weights"]
    ):
        raise ValueError("different review snapshot")
    return path


def score(cache, path, request, scope, review, curve, *, archived=None):
    sha = request["sha256"]
    file = cache / (sha + "-" + scope + ".json")
    if file.is_symlink() or archived is not None and not file.is_file():
        raise ValueError("unsafe review receipt")
    exists = file.is_file()
    if not exists:
        print(
            f"stage=offline_review phase={curve.stage} step={request['step']} "
            f"scope={scope} status=starting sha256={sha}",
            flush=True,
        )
    record = json.loads(file.read_text()) if exists else review(path, sha, scope)
    detail = None if exists else record.pop("diagnostics", None)
    if (
        set(record) != {"sha256", "scores"}
        or record["sha256"] != sha
        or (
            on_track.file_digest(path) != sha
            if archived is None
            else review_rules.digest(record) != archived.get(scope)
        )
    ):
        raise ValueError("unmatched offline review")
    review_rules.validate(record["scores"], scope)
    curve.add(request, record, detail, cached=exists)
    if not exists:
        on_track._commit(file, record)
    return record


def decide(root, state, fast, confirmations, review, released, curve):
    """Recheck the three exact warning snapshots. Missing scores block handoff."""
    stage = curve.stage
    decision = review_rules.trajectory(fast, stage=stage, confirmations=confirmations)
    if not decision["stop"] or not review_rules.can_confirm(state):
        return decision
    step = fast[-1]["step"]
    print(f"stage=offline_review step={step} warning=fast_loss confirming=48", flush=True)
    full = []
    for record in fast[-3:]:
        request = {k: record[k] for k in ("step", "weights", "sha256")}
        archived = released.get(request["sha256"])
        path = None if archived is not None else snapshot(root, stage, request)
        full.append(score(root / "offline", path, request, stage, review, curve, archived=archived))
    confirmations[str(step)] = full
    return review_rules.trajectory(fast, stage=stage, confirmations=confirmations)


def run(root, review):
    """Reuse completed split scores on the same weights. Never edit a trainer checkpoint."""
    deferred.guard(root)
    _, entry = checkpoint_store.latest(root)
    digest = entry["sha256"]
    state = checkpoint_store._load(root, previous=False)
    marker = deferred.pending(state)
    dest = deferred.receipt_path(root, digest)
    if dest.is_symlink() or dest.parent.is_symlink():
        raise ValueError("unsafe offline review path")
    dest.parent.mkdir(exist_ok=True)
    stage = marker["stage"]
    curve = dev_metrics.Curve(dest.parent, stage, digest)
    if dest.exists():
        previous = deferred.read(root, digest)
        deferred.approved(state, digest, previous, final=False)
        for (request, _), item in zip(deferred.scopes(marker), previous["results"], strict=True):
            curve.add(request, item, None, cached=True)
        curve.finish()
        print(f"stage=offline_review decision={previous['status']} cached=true", flush=True)
        return previous
    results = []
    fast = []
    confirmations = {}
    archive = dest.parent / "released.json"
    if archive.is_symlink():
        raise ValueError("unsafe snapshot archive")
    released = json.loads(archive.read_bytes()) if archive.exists() else {}
    for request, scope in deferred.scopes(marker):
        archived = released.get(request["sha256"])
        path = None if archived is not None else snapshot(root, stage, request)
        item = score(dest.parent, path, request, scope, review, curve, archived=archived)
        results.append(item)
        if scope == "fast":
            fast.append(dict(**request, fast=item["scores"]))
            decision = decide(root, state, fast, confirmations, review, released, curve)
            if curve.printed or decision["stop"]:
                print(
                    f"stage=offline_review step={request['step']} "
                    f"best_step={decision['best_step']} "
                    f"consecutive_increases={decision['increases']} stop={decision['stop']}",
                    flush=True,
                )
            if decision["stop"]:
                break
        elif request["step"] == 0:
            baseline = item["scores"]
        else:
            decision = review_rules.boundary(baseline, item["scores"], stage)

    curve.finish()
    receipt = dict(checkpoint=digest, results=results)
    if confirmations:
        receipt["confirmations"] = confirmations
    if decision["stop"]:
        failed = dict(**receipt, status="REJECT", decision=decision)
        on_track._commit(dest.parent / "rejected.json", failed)
        on_track._commit(dest, failed)
        print(f"stage=offline_review phase={stage} decision=REJECT", flush=True)
        raise stability.Stop("off-worker development review rejected the checkpoint")
    deferred.guard(root)
    if checkpoint_store.latest(root)[1]["sha256"] != digest:
        raise ValueError("training checkpoint changed during review")
    receipt["status"] = "PASS" if marker["complete"] else "PARTIAL"
    verified = deferred.approved(state, digest, receipt, final=False)
    index = deferred.retained(marker, verified)
    for request in index["snapshots"]:
        snapshot(root, stage, request)
    on_track._commit(dest.with_suffix(".retained.json"), index)
    best = index["best_step"]
    print(f"stage=offline_review decision={receipt['status']} best_step={best}", flush=True)
    on_track._commit(dest, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.stage_dir, dev_metrics.Reviewer(args.tables, threads=args.threads))


if __name__ == "__main__":
    main()
