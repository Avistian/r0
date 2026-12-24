"""Summarize one approved window offline. No labels or development results are inputs."""

import math
from collections import defaultdict
from statistics import fmean

from graph_supply import adaptive, equal, pressure

from . import loss_priority


def _modes(record, focus, digest):
    targets = [slot for slot in record["slots"] if slot in focus.targets]
    seal, picks = record.get("selection", (digest, ()))
    if seal != digest or [r[0] for r in picks] != targets:
        raise ValueError("unmatched choices")
    modes = {}
    for slot, outcome, attempts in picks:
        if outcome not in ("priority", "limit") or attempts not in range(3):
            raise ValueError("unexpected choice")
        if outcome == "limit" and attempts != 2:
            raise ValueError("incomplete choice history")
        modes[slot] = ("directed_" if slot in focus.directed else "base_") + outcome
    return modes


class Window:
    """Recover the generator from the immutable slot and accepted address in the journal."""

    def __init__(self, case, groups, focus, digest):
        self.case = case
        self.groups = groups
        self.focus = focus
        self.digest = digest
        self.seen = set()
        self.measured = defaultdict(lambda: [0, 0.0])

    def observe(self, record):
        gid = record["gid"]
        if (
            gid in self.seen
            or gid not in range(len(self.groups))
            or self.case.seed != record["seed"]
            or self.case.offset != record["offset"]
        ):
            raise ValueError("wrong or repeated update")
        group = self.groups[gid]
        slots = group.slots
        costs = record.get("table_loss")
        if (
            tuple(record["slots"]) != slots
            or record["count"] != len(slots)
            or len(record["addresses"]) != len(slots)
            or type(costs) is not list
            or len(costs) != len(slots)
            or not all(type(v) is float and 0 <= v < math.inf for v in costs)
            or not math.isclose(fmean(costs), record["loss"], rel_tol=0.02, abs_tol=1e-6)
        ):
            raise ValueError("invalid update losses")
        modes = _modes(record, self.focus, self.digest)
        row, col = divmod(pressure.cell(group.rows, group.width), len(pressure.COLS))
        incoming = []
        for slot, address, loss in zip(slots, record["addresses"], costs, strict=True):
            role, k, _ = self.case.role(slot)
            if bool(k) != record["classification"] or (role == "equal" and slot in modes):
                raise ValueError("unexpected update assignment")
            family = "graph_scm"
            if role == "equal":
                family = equal.CONTROL.proposal(address).family
            key = row, col, k, role, family, modes.get(slot, "ordinary")
            incoming.append((key, loss))
        self.seen.add(gid)
        for key, loss in incoming:
            cell = self.measured[key]
            cell[0] += 1
            cell[1] += loss

    def finish(self):
        if len(self.seen) != len(self.groups):
            raise ValueError("incomplete update window")
        cells = [
            dict(height=r, width=c, classes=k, group=g, family=f, mode=m, count=n, loss=x)
            for (r, c, k, g, f, m), (n, x) in sorted(self.measured.items())
        ]
        return dict(tables=sum(x["count"] for x in cells), cells=cells)


def _windows(window):
    """Match within exact class count and joint shape. Exclude every previous nomination."""
    by_class = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for r in window["cells"]:
        if r["mode"] != "ordinary" or r["family"] != "graph_scm":
            continue
        key = (r["classes"], r["height"], r["width"])
        cell = by_class[key][r["group"]]
        cell[0] += r["count"]
        cell[1] += r["loss"]
    result = defaultdict(lambda: [0, 0.0])
    for (k, _r, _c), roles in by_class.items():
        means = {g: loss / n for g, (n, loss) in roles.items() if n >= 8}
        if len(means) < 3 or not (base := fmean(means.values())):
            continue
        for g, mean in means.items():
            n = min(128, roles[g][0])
            stat = result[adaptive.head(k), g]
            stat[0] += n
            stat[1] += n * max(-0.5, min(0.5, mean / base - 1))
    return result


def excess(history):
    """Shrink noisy family estimates. This signal is only used with independent evidence."""
    records = [_windows(w) for w in history]
    weights, summary = [], []
    for task in range(3):
        scores = []
        for group in pressure.GROUPS:
            parts = [w[task, group] for w in records if (task, group) in w]
            count = sum(n for n, _ in parts)
            score = 0.0
            if len(parts) >= 6 and count >= 300:
                score = loss_priority._positive([x / n for n, x in parts]) * count / (count + 500)
            summary.append(
                dict(task=task, group=group, count=count, windows=len(parts), score=score)
            )
            scores.append(score)
        weights.append(loss_priority._scale(scores))
    return weights, summary
