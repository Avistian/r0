"""Two-specialist stage validation for calibrated training, separate from speed trials."""

import re
import time

from . import (
    campaign,
    deferred,
    event_journal,
    input_receipts,
    on_track,
    pinned,
    session_inventory,
    stability,
)
from . import stage_checkpoint as checkpoint


class Session:
    """Hold reference scores per head and commit only fully consumed input windows.

    Pass defer_reviews=True to queue development snapshots and run synthetic
    checks inline. A local reviewer supports earlier synchronous runs.
    The caller supplies the replay-checked order and distinct stage roots.
    """

    def __init__(
        self,
        root,
        windows,
        plans,
        validate=None,
        *,
        panel=None,
        reviewer=None,
        defer_reviews=False,
        inventory=None,
        diagnostic=False,
        partial=False,
        layout=None,
        resume_run=False,
        resume_approval=None,
        previous=False,
        older=False,
        clock=time.monotonic,
    ):
        self.monitor = None
        if resume_approval is not None and (
            not defer_reviews or not resume_run or previous or older
        ):
            raise ValueError("review approval applies only to the latest deferred checkpoint")
        if (
            type(defer_reviews) is not bool
            or defer_reviews
            and any(x is not None for x in (reviewer, validate, panel))
        ):
            raise ValueError("deferred reviews cannot have an inline evaluator")
        monitored = defer_reviews or reviewer is not None
        monitor_type = deferred.Monitor if defer_reviews else on_track.Monitor
        if layout is not None and not monitored:
            raise ValueError("campaign allocation requires a development reviewer")
        if defer_reviews:
            panel = deferred.VERSION
        elif reviewer is not None:
            if not callable(reviewer) or validate is not None or panel is not None:
                raise ValueError("use only the fixed validation protocol with a reviewer")
            panel = on_track.VERSION
        elif panel in (on_track.VERSION, deferred.VERSION) or any(
            getattr(w.trainer, "review_required", False) for w in windows.values()
        ):
            raise ValueError("continuing a monitored stage requires a reviewer")
        elif not (callable(validate) and isinstance(panel, str) and panel.strip()):
            raise ValueError("versioned synthetic validation required")
        if (
            type(previous) is not bool
            or type(older) is not bool
            or (previous or older)
            and not resume_run
            or previous
            and older
        ):
            raise ValueError("previous checkpoint requires explicit resume")
        self.windows = windows
        self.plans = {k: dict(p, validation_panel=panel) for k, p in plans.items()}
        if inventory is None and any(p.get("offset", 0) >= campaign.FIRST for p in plans.values()):
            raise ValueError("campaign training requires a stage input inventory")
        self.inventory = None
        self.receipts = None
        self.series = None
        self.diagnostic = diagnostic
        if layout is not None and (inventory is None or diagnostic):
            raise ValueError("campaign allocation requires online receipts and a full inventory")
        if type(diagnostic) is not bool or diagnostic and inventory is None:
            raise ValueError("diagnostic requires an input inventory")
        if (
            type(partial) is not bool
            or partial
            and (inventory is None or diagnostic or layout is not None)
        ):
            raise ValueError("a partial run requires online receipts without a campaign allocation")
        if inventory is not None and layout is None and not (diagnostic or partial):
            raise ValueError("declare the campaign allocation or explicitly request a partial run")
        for w in windows.values():
            prior = getattr(w.trainer, "campaign_layout", None)
            if prior is not None and prior != layout:
                raise ValueError("changed campaign allocation after stage transfer")
            if layout is not None and w.trainer.stage != "A" and not resume_run and prior is None:
                raise ValueError("missing prior stage transfer for campaign allocation")
        if inventory is not None:
            self.inventory = session_inventory.Inventory(inventory)
            self.plans = {k: self.inventory.bind(p) for k, p in self.plans.items()}
            if layout is not None:
                self.inventory.require_stage(layout)
            for k, w in windows.items():
                if "allocation" in self.plans[k]:
                    raise ValueError(
                        "pass the campaign allocation separately from the optimizer plan"
                    )
                if layout is not None:
                    self.plans[k]["allocation"] = session_inventory.allocation_key(layout)
                if diagnostic:
                    if not re.fullmatch("[0-9a-f]{64}", self.plans[k].get("receipt", "")):
                        raise ValueError("missing diagnostic tape identity")
                    self.plans[k]["diagnostic"] = True
                elif "receipt" in self.plans[k] or "diagnostic" in self.plans[k]:
                    raise ValueError("offline receipt requires an explicit diagnostic")
                if self.plans[k]["steps"] < self.inventory.max_steps(k, w.target):
                    raise ValueError("optimizer limit cannot cover input inventory in every order")
        checkpoint._pair_identity(windows, self.plans)
        checkpoint._fresh(windows)
        self.stage = self.plans[True]["stage"]
        self.root = root
        self.clock = clock
        self.validate = validate
        self.stopped = False
        self.due = False
        root.mkdir(exist_ok=True, parents=True)
        if root.is_symlink() or (root / "events.jsonl").is_symlink():
            raise ValueError("invalid stage folder")
        if resume_run:
            self.cursor, parent = checkpoint.restore_pair(
                root, windows, self.plans, previous=previous, older=older
            )
            if not parent:
                raise ValueError("missing stage journal parent")
            if self.inventory is not None:
                self.inventory.check_progress(self.cursor, self.windows)
                if not diagnostic and parent.get("prepared_tables") != self.cursor:
                    raise ValueError("incomplete campaign input receipt")
            if not all(w.trainer.reference for w in windows.values()):
                raise ValueError("missing validation baseline")
            self.events = event_journal.Events(root)
            if monitored:
                self.monitor = monitor_type(
                    root,
                    self.stage,
                    reviewer,
                    self._log,
                    parent=parent,
                    step=sum(w.step for w in windows.values()),
                    **({"approval": resume_approval} if resume_approval is not None else {}),
                )
            self._log(
                "restored",
                previous=previous,
                older=older,
                parent_bytes=parent["bytes"],
                torn_bytes=self.events.torn_bytes,
            )
        else:
            if any(root.iterdir()):
                raise ValueError("fresh stage requires an empty directory")
            self.events = event_journal.Events(root)
            self.cursor = 0
            if monitored:
                self.monitor = monitor_type(root, self.stage, reviewer, self._log)
                self.monitor.check(windows)
            else:
                for key in (True, False):
                    windows[key].trainer.reference = {}
                    self._evaluate(key)
            self._save()
        self.last = clock()

    def _log(self, section, **result):
        event = dict(
            section=section,
            stage=self.stage,
            cursor=self.cursor,
            class_step=self.windows[True].step,
            reg_step=self.windows[False].step,
            **result,
        )
        self.events.append(event)

    def _evaluate(self, key):
        w = self.windows[key]
        checkpoint.validate_head(
            w.trainer,
            lambda: self.validate(w.trainer, w.step),
            lambda scores: self._log("validation", classification=key, scores=scores),
        )
        w.trainer.validated_tables = w.tables
        self.due = True

    def _save(self):
        journal = self.events.seal()
        if self.monitor is not None:
            journal["validation"] = self.monitor.marker
        if self.inventory is not None and not self.diagnostic:
            journal["prepared_tables"] = self.cursor
        entry = checkpoint.save_pair(self.root, self.windows, self.plans, journal=journal)
        self.last = self.clock()
        self.due = False
        self._log("saved", sha256=entry["sha256"])

    def _halt(self, exc):
        self.stopped = True
        self._log("halt", reason=f"{type(exc).__name__} {exc}"[:480])

    def _check(self):
        if self.stopped:
            raise stability.Stop("stage halted")
        if (self.root / "STOP").exists():
            raise stability.Stop("operator stop")

    def verify_series(self, series, *, replay=None):
        self._check()
        if self.inventory is not None:
            self.inventory.verify(self.cursor, series)
            if not self.diagnostic:
                current = self.receipts
                if current is not None and current.position < len(current.series.groups):
                    if current.series.cases != series.cases or current.replay is not replay:
                        raise ValueError("cannot replace an unfinished series or approved replay")
                    return
                self.receipts = input_receipts.Receipts(series, replay)
                self.start = self.cursor
        elif series.cases[0].offset >= campaign.FIRST or any(
            p["offset"] >= campaign.FIRST for p in self.plans.values()
        ):
            raise ValueError("campaign training requires a stage input inventory")

        self.series = series

    def add(self, batch, *, last, source=None, **options):
        """Check the classifier and regressor at their own optimizer steps."""
        try:
            self._check()
            head = batch.classification
            w = self.windows[head]
            target = self.plans[head]["steps"]
            if w.step >= target:
                raise stability.Stop("specialist stage complete")
            goal = None if self.inventory is None else self.inventory.goal(head)
            if goal is not None and w.tables + w.pending + len(batch.values) > goal:
                raise stability.Stop("specialist input inventory exceeded")
            if goal is not None and not self.diagnostic:
                if self.receipts is None:
                    raise ValueError("missing campaign input receipt")
                source = self.receipts.accept(source, batch, last)
            elif isinstance(source, pinned.Prepared):
                source = source.event(self.series)
            n, f = batch.values.shape[1:]
            if not (1 <= n <= stability.STAGES[self.stage][0] and 1 <= f <= 512):
                raise ValueError("unexpected stage dimensions")
            row = w.add(batch, last=last, table_goal=goal, **options)
            if row["stepped"] and isinstance(self.monitor, deferred.Monitor):
                deferred.check_weights(w.trainer.net)
            self.cursor += row["count"]
            self._log(
                "update", lr=w.trainer.optimizer.param_groups[0]["lr"], **row, **(source or {})
            )
            complete = w.step == target if goal is None else w.tables == goal
            if row["stepped"] and self.monitor is not None:
                if self.monitor.check(self.windows):
                    self.due = True
            elif row["stepped"] and (w.step % stability.VALIDATE_STEPS == 0 or complete):
                self._evaluate(head)
            return row
        except Exception as exc:
            self._halt(exc)
            raise

    def boundary(self, expected, *, end=False):
        """Defer timer and validation saves until both accumulators have flushed."""
        try:
            self._check()
            checkpoint._check_heads(self.windows)
            if self.inventory is not None:
                self.inventory.check_progress(self.cursor, self.windows)
                if not self.diagnostic and (
                    self.receipts is None
                    or not self.receipts.boundary
                    or self.start + self.receipts.consumed != self.cursor
                ):
                    raise ValueError("incomplete campaign window receipt")
            if (
                expected != self.cursor
                or sum(w.tables for w in self.windows.values()) != self.cursor
            ):
                raise ValueError("input cursor mismatch")
            if self.monitor is not None and all(
                w.step == self.plans[k]["steps"]
                if self.inventory is None
                else w.tables == self.inventory.goal(k)
                for k, w in self.windows.items()
            ):
                self.monitor.check(self.windows, final=True)
                self.due = True
            if end or self.due or self.clock() - self.last >= stability.CHECKPOINT_S:
                self._save()
        except Exception as exc:
            self._halt(exc)
            raise
