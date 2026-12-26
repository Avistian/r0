"""Record immutable checkpoint requests. No development data or evaluator on a learner."""

import json
import re

import torch

from . import fixed_probe, on_track, review_rules, stability

VERSION = "off-worker-v1/" + on_track.VERSION


@torch.no_grad()
def check_weights(model):
    """Inspect the updated specialist before accepting another microbatch."""
    largest = torch.nn.utils.get_total_norm(model.parameters(), norm_type=float("inf"))
    if not bool(torch.isfinite(largest)):
        raise stability.Stop("nonfinite weights after optimizer step")


def verify(marker, stage, step, *, states=None):
    """Validate training evidence. A valid request is never an approval."""
    if (
        marker.get("version") != VERSION
        or marker["stage"] != stage
        or type(marker["complete"]) is not bool
        or stage not in ("A", "B", "C")
        or type(step) is not int
        or step < 0
    ):
        raise ValueError("invalid deferred review identity")
    done = marker["complete"]
    on_track.verify_synthetic(marker, step, done)
    due = list(range(0, step + 1, review_rules.EVERY))
    if done and step != due[-1]:
        due.append(step)
    requests = marker["requests"]
    if [r["step"] for r in requests] != due or (done and step == 0):
        raise ValueError("missing deferred review request")
    for record in requests:
        if (
            set(record) != {"weights", "step", "sha256"}
            or type(record["step"]) is not int
            or any(not re.fullmatch("[0-9a-f]{64}", record[k]) for k in ("sha256", "weights"))
        ):
            raise ValueError("invalid review request")
    if (
        states is not None
        and step == due[-1]
        and on_track.fingerprint(states) != requests[-1]["weights"]
    ):
        raise stability.Stop("different deferred review weights")


class Monitor(on_track.Monitor):
    """Run only synthetic checks inline. Save the exact step even between checkpoints."""

    def __init__(self, root, stage, reviewer, emit, *, parent=None, step=0, approval=None):
        guard(root)
        if reviewer is not None or (root / "reviews").is_symlink():
            raise ValueError("deferred mode has no reviewer on the training host")
        self.root = root / "reviews"
        self.root.mkdir(exist_ok=True)
        self.index = self.root / "index.json"
        if self.index.is_symlink():
            raise ValueError("invalid deferred review index")
        self.emit = emit
        self.stage = stage
        if parent is None:
            if any(self.root.iterdir()):
                raise ValueError("previous deferred review files")
            self.marker = dict(
                version=VERSION, stage=stage, requests=[], complete=False, synthetic=[]
            )
        else:
            self.marker = parent["validation"]
            verify(self.marker, stage, step)
            if self.marker["complete"]:
                raise stability.Stop("cannot resume a finished stage")
            expired = {}
            if approval is not None:
                from . import checkpoint_store

                if checkpoint_store.latest(root)[1]["sha256"] != approval.get("checkpoint"):
                    raise ValueError("resume approval belongs to another checkpoint")
                expired = released(self.marker, approval)
                on_track.verify(
                    assemble(self.marker, approval["results"]),
                    stage,
                    step,
                    confirmations=approval.get("confirmations"),
                )
            discard = []
            for r in self.marker["requests"]:
                path = on_track._path(self.root, r["step"])
                if r["sha256"] in expired:
                    if not path.exists() and not path.is_symlink():
                        continue
                    discard.append(path)
                if on_track.file_digest(path) != r["sha256"]:
                    raise ValueError("altered deferred review snapshot")
            for path in discard:
                path.unlink()

    def check(self, windows, *, final=False):
        if self.marker["complete"]:
            raise stability.Stop("stage awaiting offline review")
        step = sum(w.step for w in windows.values())
        if not (final or step % fixed_probe.EVERY == 0 or step % review_rules.EVERY == 0):
            return False
        heads = {k: w.trainer.net for k, w in windows.items()}
        probes = self.marker["synthetic"]
        if (final or step % fixed_probe.EVERY == 0) and (not probes or probes[-1]["step"] != step):
            self.synthetic(step, heads, windows)
        if final or step % review_rules.EVERY == 0:
            weights = on_track.fingerprint(
                {on_track.HEADS[k]: net.state_dict() for k, net in heads.items()}
            )
            pending = self.marker["requests"]
            if not pending or pending[-1]["step"] != step:
                _, sha = self.snapshot(step, heads, weights)
                pending.append(dict(step=step, weights=weights, sha256=sha))
            elif weights != pending[-1]["weights"]:
                raise ValueError("different final review weights")
            self.marker["complete"] = final
            on_track._commit(
                self.index,
                dict(version=VERSION, stage=self.stage, requests=pending, complete=final),
            )
            self.emit("review_pending", **pending[-1], complete=final)
        return True


def scopes(marker):
    """Share the last snapshot when the full and fast checks coincide."""
    for r in marker["requests"]:
        if r["step"] % review_rules.EVERY == 0:
            yield r, "fast"
        if not r["step"] or (marker["complete"] and r == marker["requests"][-1]):
            yield r, marker["stage"]


def pending(state):
    marker = state["journal"]["validation"]
    plans = [p["plan"] for p in state["identity"].values()]
    if set(state["identity"]) != set(on_track.HEADS.values()) or set(state["heads"]) != set(
        state["identity"]
    ):
        raise ValueError("missing deferred specialist")
    if any(p.get("validation_panel") != VERSION or p["stage"] != marker["stage"] for p in plans):
        raise ValueError("unmatched deferred review stage")
    verify(marker, marker["stage"], state["step"], states=weights(state))
    return marker


def weights(state):
    return {k: v["model"] for k, v in state["heads"].items()}


def assemble(marker, results):
    """Validate every scored scope against the immutable checkpoint request."""
    history = []
    merged = dict(
        version=on_track.VERSION,
        stage=marker["stage"],
        synthetic=marker["synthetic"],
        history=history,
    )
    expected = list(scopes(marker))
    if len(results) != len(expected):
        raise ValueError("incomplete offline review")
    for result, (request, scope) in zip(results, expected, strict=True):
        if set(result) != {"sha256", "scores"} or result["sha256"] != request["sha256"]:
            raise ValueError("unbound review receipt")
        scores = result["scores"]
        review_rules.validate(scores, scope)
        if scope == "fast":
            history.append(dict(**request, fast=scores))
        elif request["step"] == 0:
            history[0]["entry"] = scores
        else:
            merged["final"] = dict(step=request["step"], weights=request["weights"], result=scores)
    return merged


def approved(state, digest, receipt, *, final=True):
    """Repeat the actual gates. Neither a status string nor a synthetic pass suffices."""
    marker = pending(state)
    expected = "PASS" if marker["complete"] else "PARTIAL"
    if (
        not isinstance(receipt, dict)
        or set(receipt) - {"confirmations"} != {"status", "checkpoint", "results"}
        or receipt["checkpoint"] != digest
        or receipt["status"] != expected
        or (final and not marker["complete"])
    ):
        raise stability.Stop("missing or failed off-worker review receipt")
    merged = assemble(marker, receipt["results"])
    if "confirmations" in receipt:
        if not (
            review_rules.can_confirm(state)
            and isinstance(receipt["confirmations"], dict)
            and receipt["confirmations"]
        ):
            raise ValueError("unapproved full-panel confirmations")
        merged["confirmations"] = receipt["confirmations"]
    states = weights(state)
    on_track.verify(
        merged,
        marker["stage"],
        state["step"],
        states=states,
        confirmations=receipt.get("confirmations"),
        final_states=states if marker["complete"] else None,
    )
    return merged


def receipt_path(root, digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid checkpoint digest")
    return root / "offline" / (digest + ".json")


def guard(root):
    """A failed asynchronous decision also closes later continuations of the stage."""
    rejected = root / "offline" / "rejected.json"
    if rejected.parent.is_symlink() or rejected.is_symlink() or rejected.exists():
        raise stability.Stop("unsafe or rejected off-worker review")


def retained(marker, verified):
    history = verified["history"]
    best = review_rules.trajectory(
        history, stage=marker["stage"], confirmations=verified.get("confirmations")
    )["best_step"]
    keep = {r["step"] for r in history[-3:]} | {best, marker["requests"][-1]["step"]}
    return dict(
        best_step=best,
        snapshots=[r for r in marker["requests"] if r["step"] in keep],
    )


def released(marker, receipt):
    """Keep the last three fast snapshots and the best, only after CPU review."""
    if marker["complete"] or receipt.get("status") != "PARTIAL":
        raise ValueError("only a reviewed training prefix can release old snapshots")
    merged = assemble(marker, receipt["results"])
    merged["confirmations"] = receipt.get("confirmations")
    keep = {r["sha256"] for r in retained(marker, merged)["snapshots"]}
    expired = {}
    extra = [r for window in receipt.get("confirmations", {}).values() for r in window]
    for item in receipt["results"] + extra:
        sha = item["sha256"]
        if sha not in keep:
            expired.setdefault(sha, {})[item["scores"]["scope"]] = review_rules.digest(item)
    return expired


def read(root, digest):
    guard(root)
    path = receipt_path(root, digest)
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise stability.Stop("off-worker review required")
    item = json.loads(path.read_text())
    if item.get("status") == "REJECT":
        raise stability.Stop("off-worker review rejected this checkpoint")
    # Recheck the local score files and retained snapshots before trusting a cache hit.
    source = root / "reviews" / "index.json"
    if source.is_symlink() or source.parent.is_symlink():
        raise ValueError("unsafe retained review index")
    index = json.loads(source.read_text())
    if index["version"] != VERSION:
        raise ValueError("unexpected retained review protocol")
    merged = assemble(dict(**index, synthetic=[]), item["results"])
    merged["confirmations"] = item.get("confirmations")
    expected = retained(index, merged)
    extra = [r for window in item.get("confirmations", {}).values() for r in window]
    for record in item["results"] + extra:
        sha, scope = record["sha256"], record["scores"]["scope"]
        cached = path.parent / (sha + "-" + scope + ".json")
        if (
            not re.fullmatch("[a-f0-9]{64}", sha)
            or cached.is_symlink()
            or not cached.is_file()
            or json.loads(cached.read_text()) != record
        ):
            raise ValueError("different saved scope review")
    keep = path.with_suffix(".retained.json")
    if keep.is_symlink() or not keep.is_file() or json.loads(keep.read_text()) != expected:
        raise ValueError("different retained review index")
    for record in expected["snapshots"]:
        snapshot = on_track._path(source.parent, record["step"])
        if not snapshot.is_file() or on_track.file_digest(snapshot) != record["sha256"]:
            raise ValueError("changed retained review snapshot")
    return item
