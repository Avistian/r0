"""Score immutable development requests locally after releasing the training worker."""

import argparse
import json
from pathlib import Path

import torch
from graph_supply import checkpoint_store, deferred, dev_worker, on_track, review_rules, stability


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


def score(cache, path, request, scope, review):
    sha = request["sha256"]
    file = cache / (sha + "-" + scope + ".json")
    if file.is_symlink():
        raise ValueError("unsafe review receipt")
    exists = file.is_file()
    record = json.loads(file.read_text()) if exists else review(path, sha, scope)
    if (
        set(record) != {"sha256", "scores"}
        or record["sha256"] != sha
        or on_track.file_digest(path) != sha
    ):
        raise ValueError("unmatched offline review")
    loss = review_rules.validate(record["scores"], scope)
    print(f"stage=offline_review step={request['step']} scope={scope} loss={loss:.7f}", flush=True)
    if not exists:
        on_track._commit(file, record)
    return record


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
    if dest.exists():
        previous = deferred.read(root, digest)
        deferred.approved(state, digest, previous, final=False)
        return previous
    results = []
    stage = marker["stage"]
    fast = []
    for request, scope in deferred.scopes(marker):
        path = snapshot(root, stage, request)
        item = score(dest.parent, path, request, scope, review)
        results.append(item)
        if scope == "fast":
            fast.append(dict(step=request["step"], fast=item["scores"]))
            decision = review_rules.trajectory(fast)
            if decision["stop"]:
                break
        elif request["step"] == 0:
            baseline = item["scores"]
        else:
            decision = review_rules.boundary(baseline, item["scores"], stage)

    receipt = dict(checkpoint=digest, results=results)
    if decision["stop"]:
        failed = dict(**receipt, status="REJECT", decision=decision)
        on_track._commit(dest.parent / "rejected.json", failed)
        on_track._commit(dest, failed)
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
    run(args.stage_dir, dev_worker.LocalReviewer(args.tables, threads=args.threads))


if __name__ == "__main__":
    main()
