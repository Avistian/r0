"""Bounded recovery at optimizer boundaries on a deterministic input schedule."""

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch

from . import stability


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid stage checkpoint file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def latest(root, *, previous=False):
    index = root / "latest.json"
    if index.is_symlink():
        raise ValueError("invalid stage checkpoint index")
    head = json.loads(index.read_bytes())
    entry = head["previous" if previous else "current"]
    if not entry or entry["name"] not in ("stage-0.pt", "stage-1.pt", "stage-2.pt"):
        raise ValueError("no requested stage checkpoint")
    path = root / entry["name"]
    if _digest(path) != entry["sha256"]:
        raise ValueError("stage checkpoint digest mismatch")
    return path, entry


def _identity(model, plan):
    if (
        model.stage != plan["stage"]
        or model.optimizer.steps != plan["steps"]
        or not all(k in plan for k in ("seed", "offset", "version"))
    ):
        raise ValueError("incompatible stage identity")
    return dict(
        plan=plan,
        head=model.classification,
        clip=model.clip,
        peak=model.optimizer.peak,
        profile=model.net.config.profile,
        layout="v2",
        optimizer="adamw-fused",
    )


def _check_finite(tree):
    if isinstance(tree, torch.Tensor):
        if not bool(torch.isfinite(tree).all()):
            raise ValueError("nonfinite state")
    elif isinstance(tree, dict):
        for value in tree.values():
            _check_finite(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            _check_finite(value)


def save(root, model, watch, plan, *, step, cursor):
    """Keep the two committed generations. A crash may leave an unreferenced third file."""
    if (
        watch.halted
        or type(step) is not int
        or type(cursor) is not int
        or not 0 <= step <= plan["steps"]
        or cursor < step
    ):
        raise ValueError("unsafe checkpoint boundary")
    identity = _identity(model, plan)
    if getattr(model, "pending", 0):
        raise ValueError("unfinished gradient window")
    state = dict(
        identity=identity,
        step=step,
        cursor=cursor,
        model=model.net.state_dict(),
        optimizer=model.optimizer.state_dict(),
        health=watch.channels,
        reference=getattr(model, "reference", {}),
    )
    _check_finite(state)
    root.mkdir(exist_ok=True, parents=True)
    index = root / "latest.json"
    if root.is_symlink() or index.is_symlink():
        raise ValueError("invalid checkpoint root")
    active = None
    occupied = set()
    if index.exists():
        _, active = latest(root)
        if active["identity"] != identity or step <= active["step"]:
            raise ValueError("checkpoint identity changed or progress reversed")
        occupied.add(active["name"])
        before = json.loads(index.read_bytes())["previous"]
        if before:
            occupied.add(before["name"])
    elif any(root.glob("stage-*.pt")):
        raise ValueError("unrecognized previous stage files")
    name = next(f"stage-{i}.pt" for i in range(3) if f"stage-{i}.pt" not in occupied)
    with tempfile.TemporaryDirectory(dir=root) as work:
        new = Path(work) / name
        with new.open("xb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        entry = dict(name=name, sha256=_digest(new), identity=identity, step=step, cursor=cursor)
        manifest = Path(work) / "latest.json"
        with manifest.open("x") as file:
            json.dump(dict(current=entry, previous=active), file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        new.replace(root / name)
        manifest.replace(index)
    return entry


def _load(root, *, previous):
    path, entry = latest(root, previous=previous)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(entry[k] != state[k] for k in ("identity", "step", "cursor")):
        raise ValueError("checkpoint identity mismatch")
    _check_finite(state)
    return state


def resume(root, model, plan, *, previous=False):
    """Same stage only. Input order is determined by the plan and the next cursor."""
    state = _load(root, previous=previous)
    if state["identity"] != _identity(model, plan):
        raise ValueError("resume identity mismatch")
    model.net.load_state_dict(state["model"], strict=True)
    model.optimizer.load_state_dict(state["optimizer"])
    model.watch = stability.Watch()
    model.watch.channels = state["health"]
    model.reference = state["reference"]
    return state["step"], state["cursor"]


def advance(root, model, *, source_digest, evidence):
    """Load only the previous stage's approved weights into a fresh optimizer."""
    expected = {"B": "A", "C": "B"}.get(model.stage)
    path, entry = latest(root)
    source = entry["identity"]
    if (
        expected is None
        or source["plan"]["stage"] != expected
        or source["head"] != model.classification
        or entry["sha256"] != source_digest
        or model.optimizer.state
        or any(s["count"] for s in model.watch.channels.values())
    ):
        raise ValueError("invalid stage transition")
    reasons = stability.blockers(model.stage, evidence)
    if reasons:
        raise stability.Stop(", ".join(reasons))
    state = _load(root, previous=False)
    if state["identity"] != source or _digest(path) != source_digest:
        raise ValueError("stage identity changed")
    model.net.load_state_dict(state["model"], strict=True)


class Session:
    """One deterministic specialist stage, without automatic restarts or LR edits.

    The caller must provide an invariant, synthetic validation callback and
    supply the step at cursor from its pinned plan. Higher scores are better.
    """

    def __init__(self, root, model, plan, validate, *, resume_run=False, clock=time.monotonic):
        self.model = model
        self.root = root
        self.plan = plan
        self.clock = clock
        self.validate = validate
        self.last = clock()
        self.stopped = False
        _identity(model, plan)
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or (root / "events.jsonl").is_symlink():
            raise ValueError("invalid stage folder")
        if resume_run:
            self.step, self.cursor = resume(root, model, plan)
            if not self.model.reference:
                raise ValueError("missing validation baseline")
            self._log("restored")
        else:
            if any(root.iterdir()):
                raise ValueError("fresh stage requires an empty directory")
            self.step = self.cursor = 0
            self.model.reference = {}
            self._evaluate()
            self._save()

    def _log(self, section, **result):
        with (self.root / "events.jsonl").open("a") as out:
            print(
                json.dumps(
                    dict(
                        section=section,
                        stage=self.plan["stage"],
                        step=self.step,
                        cursor=self.cursor,
                        **result,
                    ),
                    allow_nan=False,
                ),
                file=out,
            )

    def _evaluate(self):
        net = self.model.net
        net.eval()
        try:
            with torch.no_grad():
                scores = dict(self.validate(self.step))
        finally:
            net.train()
        ref = self.model.reference
        if (
            not scores
            or not all(math.isfinite(v) for v in scores.values())
            or (ref and scores.keys() != ref.keys())
        ):
            raise stability.Stop("invalid validation panel")
        self._log("validation", scores=scores)
        if not ref:
            self.model.reference = scores
        elif any(scores[k] < baseline - 0.02 for k, baseline in ref.items()):
            raise stability.Stop("retention regression on frozen panel")

    def _save(self):
        info = save(
            self.root, self.model, self.model.watch, self.plan, step=self.step, cursor=self.cursor
        )
        self.last = self.clock()
        self._log("saved", sha256=info["sha256"])

    def train(self, batch, **options):
        if self.stopped or self.step >= self.plan["steps"]:
            raise stability.Stop("stage halted or complete")
        try:
            if (self.root / "STOP").exists():
                raise stability.Stop("operator stop")
            rows, width = batch.values.shape[1:]
            if not 1 <= rows <= stability.STAGES[self.model.stage][0] or not 1 <= width <= 512:
                raise ValueError("unexpected stage dimensions")
            row = self.model.update(batch, step=self.step + 1, **options)
            self.step += 1
            self.cursor += row["count"]
            self._log("update", lr=self.model.optimizer.param_groups[0]["lr"], **row)
            evaluate = self.step % stability.VALIDATE_STEPS == 0 or self.step == self.plan["steps"]
            if evaluate:
                self._evaluate()
            if evaluate or self.clock() - self.last >= stability.CHECKPOINT_S:
                self._save()
            return row
        except Exception as exc:
            self.stopped = True
            self._log("halt", reason=f"{type(exc).__name__} {exc}"[:480])
            raise
