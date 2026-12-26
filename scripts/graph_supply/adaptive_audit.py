"""Count optimizer-applied choices, distinguishing ordinary admissions at the search limit."""

import math
from collections import Counter

from . import adaptive_draws


class Census:
    def __init__(self, series):
        self.series = series
        self.nominated = sum(len(w.targets) for w in series.focus)
        self.budget = None
        if any(w.extra is not None for w in series.focus):
            allowance = count = rare = 0
            for case, w in zip(series.cases, series.focus, strict=True):
                maximum = 20 * (case.count // 200)
                if (
                    w.extra is None
                    or not w.extra <= w.targets
                    or not w.extra.isdisjoint(w.directed or ())
                    or len(w.targets) > maximum
                    or any(case.role(i)[0] == "equal" for i in w.extra)
                ):
                    raise ValueError("invalid extended nominations")
                allowance += maximum
                count += len(w.extra)
                rare += sum(case.role(i) == ("typed", 2, "rare") for i in w.extra)
            self.budget = dict(
                allowance=allowance, nominated=count, rare=rare, unused=allowance - self.nominated
            )
        self.directed = None
        if any(w.directed is not None for w in series.focus):
            if any(w.directed is None or not w.directed <= w.targets for w in series.focus):
                raise ValueError("unapproved loss nomination")
            self.directed = sum(len(w.directed) for w in series.focus)
        self.redraws = Counter()
        self.duplicates = 0
        self.accepted = {}
        self.pending = {True: Counter(), False: Counter()}
        self.applied = Counter()
        self.journal = {}

    def observe(self, row):
        if row["section"] == "update":
            self._update(row)
        elif row["section"] == "attempt":
            if "focus" in row:
                self._score(row)
            elif row.get("reason") == "adaptive_redraw":
                raise ValueError("unscored adaptive refusal")

    def _score(self, row):
        gid, slot = row["gid"], row["slot"]
        window = self.series.focus[self.series.index(gid)]
        rec = row["focus"]
        vector = rec["vector"]
        key = (gid, slot)
        redraws = self.redraws[key]
        if (
            slot not in window.targets
            or slot not in self.series.groups[gid].slots
            or row["group"] == "equal"
            or row["oob"] != "accepted"
            or key in self.accepted
            or rec["redraws"] != redraws
            or rec["outcome"] != adaptive_draws.decide(window.models, vector, redraws)
            or vector[9] != row["classes"]
            or vector[3] != row["categories"] / row["width"]
            or vector[4] != row["active"] / row["width"]
        ):
            raise ValueError("wrong adaptive evidence")
        if rec["outcome"] == "redraw":
            if row["status"] != "refused" or row.get("reason") != "adaptive_redraw":
                raise ValueError("missing adaptive refusal")
            self.redraws[key] += 1
        elif row["status"] == "accepted":
            self.accepted[key] = row["address"], rec["outcome"], row["classes"]
        elif row["status"] == "refused" and row.get("reason") == "duplicate_feature_matrix":
            self.duplicates += 1
        else:
            raise ValueError("unexpected adaptive outcome")

    def _update(self, row):
        gid = row["gid"]
        window = self.series.focus[self.series.index(gid)]
        if self.directed is not None:
            values = row.get("table_loss")
            if (
                type(values) is not list
                or len(values) != len(row["slots"])
                or any(type(v) is not float or not 0 <= v < math.inf for v in values)
            ):
                raise ValueError("incomplete table losses")
        pending = self.pending[row["classification"]]
        recorded = []
        for slot, address in zip(row["slots"], row["addresses"], strict=True):
            if slot in window.targets:
                evidence = self.accepted.pop((gid, slot), None)
                if (
                    not evidence
                    or evidence[0] != address
                    or bool(evidence[2]) != row["classification"]
                ):
                    raise ValueError("unmatched adaptive learner input")
                _, outcome, classes = evidence
                recorded.append([slot, outcome, self.redraws[(gid, slot)]])
                pending[outcome] += 1
                if window.extra is not None and slot in window.extra:
                    pending["extra_" + outcome] += 1
                if window.directed is not None and slot in window.directed:
                    pending["loss_" + outcome] += 1
                if outcome == "priority":
                    pending[{0: "regression", 2: "binary"}.get(classes, "multiclass")] += 1
        if recorded:
            self.journal[gid] = [self.series.focus_sha, recorded]
        if row["stepped"]:
            self.applied.update(pending)
            pending.clear()

    def line(self):
        extra = ""
        if self.directed is not None:
            extra = (
                f" loss_nominated={self.directed} loss_priority={self.applied['loss_priority']}"
                f" loss_limit={self.applied['loss_limit']}"
            )
        if self.budget is not None:
            extra += (
                f" nomination_cap={self.budget['allowance']} unused_slots={self.budget['unused']}"
                f" extra_nominated={self.budget['nominated']} extra_rare={self.budget['rare']}"
                f" extra_priority={self.applied['extra_priority']}"
                f" extra_limit={self.applied['extra_limit']}"
            )
        return (
            f"stage=adaptive nominated={self.nominated} "
            f"priority_applied={self.applied['priority']} "
            f"limit_applied={self.applied['limit']} "
            f"redraws={self.redraws.total()} duplicate_refusals={self.duplicates}{extra}"
        )

    def finish(self, selections=None):
        if selections is not None and selections != self.journal:
            raise ValueError("different adaptive checkpoint journal")
        if (
            self.accepted
            or any(self.pending.values())
            or self.applied["priority"] + self.applied["limit"] != self.nominated
        ):
            raise ValueError("incomplete adaptive optimizer coverage")
        result = dict(
            nominated=self.nominated,
            priority=self.applied["priority"],
            limit=self.applied["limit"],
            by_task={t: self.applied[t] for t in ("binary", "multiclass", "regression")},
            redraws=self.redraws.total(),
            duplicates=self.duplicates,
        )
        if self.directed is not None:
            priority = self.applied["loss_priority"]
            limit = self.applied["loss_limit"]
            if priority + limit != self.directed:
                raise ValueError("incomplete loss-directed receipt")
            result["pressure"] = dict(nominated=self.directed, priority=priority, limit=limit)
        if self.budget is not None:
            priority = self.applied["extra_priority"]
            limit = self.applied["extra_limit"]
            if priority + limit != self.budget["nominated"]:
                raise ValueError("incomplete extended nomination receipt")
            result["allocation"] = dict(**self.budget, priority=priority, limit=limit)
        return result
