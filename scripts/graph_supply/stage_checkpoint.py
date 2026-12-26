"""Bounded recovery at optimizer boundaries on a deterministic input schedule."""

import json
import math
import time

import torch

from . import campaign, deferred, event_journal, on_track, stability
from .checkpoint_store import _commit, _digest, _load, _recovery
from .checkpoint_store import latest as latest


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
        optimizer=getattr(model.optimizer, "identity", "adamw-fused"),
    )


def save(root, model, watch, plan, *, step, cursor):
    """Keep three generations. A crash may leave an unreferenced fourth file."""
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
    return _commit(
        root, dict(identity=identity, step=step, cursor=cursor, **_snapshot(model, watch)), (model,)
    )


def _snapshot(model, watch):
    return dict(
        model=model.net.state_dict(),
        optimizer=model.optimizer.state_dict(),
        health=watch.channels,
        reference=getattr(model, "reference", {}),
        validated_tables=getattr(model, "validated_tables", None),
    )


def resume(root, model, plan, *, previous=False, older=False):
    """Same stage only. Input order is determined by the plan and the next cursor."""
    recovery = _recovery(root, previous, older)
    state = _load(root, previous=previous, older=older)
    if state["identity"] != _identity(model, plan):
        raise ValueError("resume identity mismatch")
    _restore(model, state)
    model.recovery_index = recovery
    return state["step"], state["cursor"]


def _restore(model, state):
    model.net.load_state_dict(state["model"], strict=True)
    model.optimizer.load_state_dict(state["optimizer"])
    model.watch = stability.Watch()
    model.watch.channels = state["health"]
    model.reference = state["reference"]
    model.validated_tables = state.get("validated_tables")


def advance(root, model, *, source_digest, evidence):
    """Load only the previous stage's approved weights into a fresh optimizer."""
    expected = {"B": "A", "C": "B"}.get(model.stage)
    path, entry = latest(root)
    source = entry["identity"]
    if (
        expected is None
        or "plan" not in source
        or source["plan"]["stage"] != expected
        or entry["step"] != source["plan"]["steps"]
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


_HEADS = {True: "classification", False: "regression"}


def _check_heads(windows):
    if set(windows) != set(_HEADS) or any(type(k) is not bool for k in windows):
        raise ValueError("two specialists required")
    if any(windows[k].trainer.classification is not k for k in _HEADS):
        raise ValueError("wrong specialist")
    if any(w.pending or w.trainer.pending or w.total_loss for w in windows.values()):
        raise ValueError("pending gradients at paired checkpoint")


def _fresh(windows):
    if any(
        w.step
        or w.tables
        or w.trainer.optimizer.state
        or w.trainer.watch.halted
        or any(s["count"] for s in w.trainer.watch.channels.values())
        for w in windows.values()
    ):
        raise ValueError("paired restore requires fresh specialists")


def _pair_identity(windows, plans):
    _check_heads(windows)
    if set(plans) != set(_HEADS) or any(type(k) is not bool for k in plans):
        raise ValueError("two specialist plans required")
    common = [{k: v for k, v in p.items() if k != "steps"} for p in plans.values()]
    if common[0] != common[1]:
        raise ValueError("specialist input plans differ")
    return {
        name: dict(_identity(windows[key].trainer, plans[key]), target=windows[key].target)
        for key, name in _HEADS.items()
    }


def _pair_progress(identity, states):
    """The two independent optimizer clocks may differ. The cursor counts used tables."""
    steps = tables = 0
    for name in _HEADS.values():
        state = states[name]
        count = state["step"]
        if (
            type(count) is not int
            or type(state["tables"]) is not int
            or not 0 <= count <= identity[name]["plan"]["steps"]
            or state["tables"] < 0
            or state["health"][name]["count"] != count
        ):
            raise ValueError("incorrect specialist clock")
        steps += count
        tables += state["tables"]
    return steps, tables


def save_pair(root, windows, plans, *, journal=None):
    """Publish both fully flushed specialists as one atomic commit at a window boundary."""
    identity = _pair_identity(windows, plans)
    states = {}
    for k, name in _HEADS.items():
        w = windows[k]
        t = w.trainer
        if t.watch.halted:
            raise ValueError("halted specialist")
        states[name] = dict(step=w.step, tables=w.tables, **_snapshot(t, t.watch))
    step, cursor = _pair_progress(identity, states)
    if plans[True].get("validation_panel") in (on_track.VERSION, deferred.VERSION):
        _verify_reviews(journal, plans, states, step)
    return _commit(
        root,
        dict(identity=identity, step=step, cursor=cursor, heads=states, journal=journal),
        tuple(w.trainer for w in windows.values()),
    )


def _verify_reviews(journal, plans, states, step):
    marker = (journal or {}).get("validation", {})
    waiting = plans[True]["validation_panel"] == deferred.VERSION
    verify = deferred.verify if waiting else on_track.verify
    verify(
        marker,
        plans[True]["stage"],
        step,
        states={name: row["model"] for name, row in states.items()},
    )
    initial = marker["synthetic"][0]["scores"]
    for key, name in _HEADS.items():
        expected = {k: v for k, v in initial.items() if (k != "regression") == key}
        if states[name]["reference"] != expected:
            raise ValueError("different synthetic reference in checkpoint")
    if waiting:
        counts = plans[True].get("inventory_heads")
        done = all(
            states[name]["tables"] == counts[i]
            if counts
            else states[name]["step"] == plans[k]["steps"]
            for i, (k, name) in enumerate(_HEADS.items())
        )
        if marker["complete"] != done:
            raise stability.Stop("inconsistent deferred stage boundary")
    elif not marker.get("final") and all(
        states[name]["step"] == plans[k]["steps"] for k, name in _HEADS.items()
    ):
        raise stability.Stop("missing full stage review")


def resume_pair(root, windows, plans, *, previous=False, older=False):
    """Resume both specialists into fresh windows or raise before starting further work."""
    return restore_pair(root, windows, plans, previous=previous, older=older)[0]


def restore_pair(root, windows, plans, *, previous, older=False):
    """Return the cursor and journal marker from the same verified checkpoint."""
    identity = _pair_identity(windows, plans)
    _fresh(windows)
    recovery = _recovery(root, previous, older)
    state = _load(root, previous=previous, older=older)
    if state["identity"] != identity or _pair_progress(identity, state["heads"]) != (
        state["step"],
        state["cursor"],
    ):
        raise ValueError("paired checkpoint identity mismatch")
    if plans[True].get("validation_panel") in (on_track.VERSION, deferred.VERSION):
        _verify_reviews(state["journal"], plans, state["heads"], state["step"])
    for k, name in _HEADS.items():
        saved = state["heads"][name]
        _restore(windows[k].trainer, saved)
        windows[k].trainer.recovery_index = recovery
        windows[k].step = saved["step"]
        windows[k].tables = saved["tables"]
    return state["cursor"], state["journal"]


def replay_inputs(root, series, *, inventory, previous=False, older=False):
    """Rebuild the delivery order for complete, committed campaign windows."""
    from .session_inventory import Inventory

    state = _load(root, previous=previous, older=older)
    planned = Inventory(inventory)
    if not state.get("journal") or not state.get("heads"):
        raise ValueError("missing paired input journal")
    for name in _HEADS.values():
        plan = state["identity"][name]["plan"]
        if planned.bind(plan) != plan:
            raise ValueError("missing input inventory")
    initial = campaign.window_start(planned.first.first, planned.count)
    begin = (series.cases[0].offset - initial) // campaign.STRIDE
    planned.verify(begin, series)
    if begin + series.total > state["cursor"]:
        raise ValueError("uncommitted source window")
    return event_journal.replay(root, state["journal"], begin, series)


def advance_pair(
    root,
    windows,
    *,
    source_digest,
    evidence,
    layout=None,
    inventory=None,
    approval=None,
    metered=False,
):
    """Advance the complete pair together. New optimizers and watches keep their initial state."""
    _check_heads(windows)
    _fresh(windows)
    stage = windows[True].trainer.stage
    expected = {"B": "A", "C": "B"}.get(stage)
    path, entry = latest(root)
    source = entry["identity"]
    if (
        expected is None
        or entry["sha256"] != source_digest
        or set(source) != set(_HEADS.values())
        or any(
            source[name]["plan"]["stage"] != expected
            or source[name]["head"] is not k
            or windows[k].trainer.stage != stage
            or source[name]["profile"] != windows[k].trainer.net.config.profile
            for k, name in _HEADS.items()
        )
    ):
        raise ValueError("invalid paired transition identity")
    state = _load(root, previous=False)
    if state["identity"] != source or _digest(path) != source_digest:
        raise ValueError("paired checkpoint identity changed")
    heads = state["heads"]
    if _pair_progress(source, heads) != (state["step"], state["cursor"]):
        raise ValueError("unfinished source stage")
    for key, name in _HEADS.items():
        plan = source[name]["plan"]
        saved = heads[name]
        if plan["offset"] >= campaign.FIRST:
            if (
                state.get("journal") is None
                or not plan.get("inventory_sha256")
                or not plan.get("inventory_heads")
                or saved["tables"] != plan["inventory_heads"][0 if key else 1]
                or saved.get("validated_tables") != saved["tables"]
                or not saved["reference"]
            ):
                raise ValueError("unfinished or unvalidated input inventory")
        elif saved["step"] != plan["steps"]:
            raise ValueError("unfinished source stage")
    campaign_stage = source["classification"]["plan"]["offset"] >= campaign.FIRST
    if campaign_stage:
        from .session_inventory import check_completion

        check_completion(state, layout, inventory)
    panel = source["classification"]["plan"].get("validation_panel")
    monitored = panel in (on_track.VERSION, deferred.VERSION)
    if campaign_stage and not monitored:
        raise ValueError("campaign transfer requires a full development review")
    if approval is not None and panel != deferred.VERSION:
        raise ValueError("unexpected offline approval")
    if panel == deferred.VERSION:
        deferred.guard(root)
        if approval is None:
            approval = deferred.read(root, source_digest)
        deferred.approved(state, source_digest, approval)
    elif monitored:
        on_track.verify(
            (state.get("journal") or {}).get("validation", {}),
            expected,
            state["step"],
            final_states={key: entry["model"] for key, entry in heads.items()},
        )
    if metered and (
        not campaign_stage
        or panel != deferred.VERSION
        or layout.counts != (40_950_000, 3_150_000, 900_000)
    ):
        raise ValueError("invalid measured-cost transfer")
    reasons = stability.blockers(stage, evidence, metered=metered)
    if reasons:
        raise stability.Stop(", ".join(reasons))
    for k, name in _HEADS.items():
        windows[k].trainer.net.load_state_dict(heads[name]["model"], strict=True)
        if monitored:
            windows[k].trainer.review_required = True
        if campaign_stage:
            windows[k].trainer.campaign_layout = layout


def validate_head(model, evaluate, record):
    """Only labeled synthetic holdouts reach evaluate. Every score is higher-is-better."""
    net = model.net
    training = net.training
    net.eval()
    try:
        with torch.no_grad():
            scores = dict(evaluate())
    finally:
        net.train(training)
    ref = model.reference
    if (
        not scores
        or not all(isinstance(k, str) and k and math.isfinite(v) for k, v in scores.items())
        or (ref and scores.keys() != ref.keys())
    ):
        raise stability.Stop("invalid validation panel")
    record(scores)
    if not ref:
        model.reference = scores
    elif any(scores[k] < baseline - 0.02 for k, baseline in ref.items()):
        raise stability.Stop("retention regression on frozen panel")


class Session:
    """One deterministic specialist stage, without automatic restarts or LR edits.

    The caller must provide an invariant, synthetic validation callback and
    supply the step at cursor from its pinned plan. Higher scores are better.
    """

    def __init__(
        self, root, model, plan, validate, *, resume_run=False, previous=False, clock=time.monotonic
    ):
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
        if type(previous) is not bool or previous and not resume_run:
            raise ValueError("previous checkpoint requires explicit resume")
        if resume_run:
            self.step, self.cursor = resume(root, model, plan, previous=previous)
            if not self.model.reference:
                raise ValueError("missing validation baseline")
            self._log("restored", previous=previous)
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
        validate_head(
            self.model,
            lambda: self.validate(self.step),
            lambda scores: self._log("validation", scores=scores),
        )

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
