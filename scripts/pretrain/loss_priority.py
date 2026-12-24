"""Derive bounded nomination weights from earlier training and synthetic measurements."""

import math
from collections import defaultdict
from statistics import fmean, stdev

from graph_supply import adaptive, pressure


def _positive(values):
    """Discount volatile differences and shrink small excesses toward zero."""
    return max(0.0, fmean(values) - stdev(values) / math.sqrt(len(values)))


def _scale(values):
    largest = max(0.015, max(values))
    return [round(255 * v / largest) if v >= 0.002 else 0 for v in values]


def _aggregate(window, head):
    stats = defaultdict(lambda: [0, 0, 0.0])
    for h, row, col, n, batches, loss_sum, _ in window["bins"]:
        if (
            h not in (0, 1)
            or not 1 <= batches <= n
            or not 0 <= row < len(pressure.ROWS)
            or not 0 <= col < len(pressure.COLS)
            or not 0 <= loss_sum < math.inf
        ):
            raise ValueError("invalid historical observation")
        if h == head:
            for key in ((row, col), (row, None), (None, col), (None, None)):
                cell = stats[key]
                cell[0] += n
                cell[1] += batches
                cell[2] += loss_sum
    return stats


def _summaries(windows, head):
    samples = defaultdict(list)
    for window in windows:
        groups = _aggregate(window, head)
        total, _, value = groups[None, None]
        if not total or not value:
            continue
        baseline = value / total
        for key, (n, batches, cost) in groups.items():
            delta = max(-0.5, min(0.5, cost / n / baseline - 1))
            samples[key].append((n, batches, cost, delta))
    stats = {}
    for key, rows in samples.items():
        tables, runs, losses, excess = zip(*rows, strict=True)
        n, b = sum(tables), sum(runs)
        reliable = len(rows) >= 6 and b >= 12 and n >= 300
        stats[key] = dict(
            windows=len(rows),
            tables=n,
            batches=b,
            mean=sum(losses) / n,
            reliable=reliable,
            pressure=_positive(excess) * b / (24 + b) if reliable else 0.0,
        )
    return stats


def by_shape(windows):
    """Use only the last segment. A cell needs repeated measurements across windows."""
    weights = []
    summary = []
    for head in range(2):
        data = _summaries(windows, head)
        values = [0.0] * pressure.CELLS
        for (r, c), stat in data.items():
            if r is not None and c is not None and stat["reliable"]:
                values[r * len(pressure.COLS) + c] = max(
                    stat["pressure"],
                    0.50 * data[r, None]["pressure"],
                    0.50 * data[None, c]["pressure"],
                )
            summary.append(dict(head=head, height=r, width=c, **stat))
        weights.append(_scale(values))
    return weights, summary


def _compare(groups):
    observed = defaultdict(list)
    matched = 0
    for (_n, _f, k, _rep), pairs in groups.items():
        if set(pairs) != set(pressure.GROUPS) | {"equal"}:
            continue
        matched += 1
        # Same shape and number of classes. The anchor is the other graph sources.
        losses = {g: pairs[g][0] for g in pressure.GROUPS}
        for g, loss in losses.items():
            others = fmean(x for key, x in losses.items() if key != g)
            observed[adaptive.head(k), g].append((loss - others, *pairs[g][1:]))
    return matched, observed


def by_family(rows):
    """Compare independent first admissions, matched by shape, task and class count.

    Bound each objective relative to the support-only reference. A family needs
    learnable examples before its losses can attract any extra nominations.
    """
    groups = defaultdict(dict)
    seen = set()
    for row in rows:
        _, _, _, source, k, _, n, f, rep = row["spec"]
        key = (n, f, k, rep)
        if source not in (*pressure.GROUPS, "equal") or (key, source) in seen:
            raise ValueError("invalid or duplicate source")
        seen.add((key, source))
        group = groups[key]
        if not row["accepted"]:
            continue
        loss, base = row["loss"], row["baseline"]
        tree, model = row["tree"], row["r0"]
        if not (
            0 <= loss < math.inf and 0 <= base < math.inf and -1 <= tree <= 1 and -1 <= model <= 1
        ):
            raise ValueError("invalid comparison loss")
        fraction = loss / (base + loss) if base + loss else 0
        group[source] = (fraction, tree, model, loss)
    matched, scores = _compare(groups)
    details = []
    weights = []
    for task in range(3):
        values = []
        for group in pressure.GROUPS:
            items = scores[task, group]
            count = len(items)
            signal = sum(tree > 0.1 for _, tree, _, _ in items)
            support = count >= 8 and 4 * signal >= count
            gain = _positive([r[0] for r in items]) if support else 0.0
            values.append(gain * count / (count + 12))
            details.append(
                dict(
                    group=group,
                    task=task,
                    count=count,
                    signal=signal,
                    estimate=gain,
                    mean=fmean(r[3] for r in items) if items else None,
                    witness=sum(t > 0.1 and t > s + 0.05 for _, t, s, _ in items),
                )
            )
        weights.append(_scale(values))
    return weights, dict(matched=matched, incomplete=len(groups) - matched, groups=details)
