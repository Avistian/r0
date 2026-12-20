"""Two-specialist stage validation for calibrated training, separate from speed trials."""

import json
import time

from . import campaign, session_inventory, stability
from . import stage_checkpoint as checkpoint


class Session:
    """Hold reference scores per head and commit only fully consumed input windows.

    Supply a versioned synthetic validation panel and a callable returning an
    immutable set of higher-is-better metrics for (trainer, optimizer_step).
    The caller owns the replay-checked data order and must use distinct stage roots.
    """

    def __init__(
        self,
        root,
        windows,
        plans,
        validate,
        *,
        panel,
        inventory=None,
        resume_run=False,
        previous=False,
        clock=time.monotonic,
    ):
        if not (callable(validate) and isinstance(panel, str) and panel.strip()):
            raise ValueError("versioned synthetic validation required")
        if type(previous) is not bool or previous and not resume_run:
            raise ValueError("previous checkpoint requires explicit resume")
        self.windows = windows
        self.plans = {k: dict(p, validation_panel=panel) for k, p in plans.items()}
        self.inventory = None
        if inventory is not None:
            self.inventory = session_inventory.Inventory(inventory)
            self.plans = {k: self.inventory.bind(p) for k, p in self.plans.items()}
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
            self.cursor = checkpoint.resume_pair(root, windows, self.plans, previous=previous)
            if self.inventory is not None:
                self.inventory.boundary(self.cursor)
            if not all(w.trainer.reference for w in windows.values()):
                raise ValueError("missing validation baseline")
            self._log("restored", previous=previous)
        else:
            if any(root.iterdir()):
                raise ValueError("fresh stage requires an empty directory")
            self.cursor = 0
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
        with (self.root / "events.jsonl").open("a") as out:
            print(json.dumps(event, allow_nan=False), file=out)

    def _evaluate(self, key):
        w = self.windows[key]
        checkpoint.validate_head(
            w.trainer,
            lambda: self.validate(w.trainer, w.step),
            lambda scores: self._log("validation", classification=key, scores=scores),
        )
        self.due = True

    def _save(self):
        entry = checkpoint.save_pair(self.root, self.windows, self.plans)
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

    def verify_series(self, series):
        self._check()
        if self.inventory is not None:
            self.inventory.verify(self.cursor, series)
        elif series.cases[0].offset >= campaign.FIRST or any(
            p["offset"] >= campaign.FIRST for p in self.plans.values()
        ):
            raise ValueError("campaign training requires a stage input inventory")

    def add(self, batch, *, last, **options):
        """Check the classifier and regressor at their own optimizer steps."""
        try:
            self._check()
            head = batch.classification
            w = self.windows[head]
            target = self.plans[head]["steps"]
            if w.step >= target:
                raise stability.Stop("specialist stage complete")
            n, f = batch.values.shape[1:]
            if not (1 <= n <= stability.STAGES[self.stage][0] and 1 <= f <= 512):
                raise ValueError("unexpected stage dimensions")
            row = w.add(batch, last=last, **options)
            self.cursor += row["count"]
            self._log("update", lr=w.trainer.optimizer.param_groups[0]["lr"], **row)
            if row["stepped"] and (w.step % stability.VALIDATE_STEPS == 0 or w.step == target):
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
                self.inventory.boundary(self.cursor)
            if (
                expected != self.cursor
                or sum(w.tables for w in self.windows.values()) != self.cursor
            ):
                raise ValueError("input cursor mismatch")
            if end or self.due or self.clock() - self.last >= stability.CHECKPOINT_S:
                self._save()
        except Exception as exc:
            self._halt(exc)
            raise
