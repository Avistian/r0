"""Count optimizer-applied choices, distinguishing ordinary admissions at the search limit."""

from collections import Counter

from . import adaptive_draws


class Census:
    def __init__(self, series):
        self.series = series
        self.nominated = sum(len(w.targets) for w in series.focus)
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
        targets = self.series.focus[self.series.index(gid)].targets
        pending = self.pending[row["classification"]]
        recorded = []
        for slot, address in zip(row["slots"], row["addresses"], strict=True):
            if slot in targets:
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
                if outcome == "priority":
                    pending[{0: "regression", 2: "binary"}.get(classes, "multiclass")] += 1
        if recorded:
            self.journal[gid] = [self.series.focus_sha, recorded]
        if row["stepped"]:
            self.applied.update(pending)
            pending.clear()

    def line(self):
        return (
            f"stage=adaptive nominated={self.nominated} "
            f"priority_applied={self.applied['priority']} "
            f"limit_applied={self.applied['limit']} "
            f"redraws={self.redraws.total()} duplicate_refusals={self.duplicates}"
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
        return dict(
            nominated=self.nominated,
            priority=self.applied["priority"],
            limit=self.applied["limit"],
            by_task={t: self.applied[t] for t in ("binary", "multiclass", "regression")},
            redraws=self.redraws.total(),
            duplicates=self.duplicates,
        )
