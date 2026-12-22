"""Render the separate five-dataset comparison on nested contexts."""

import math
from statistics import fmean

from released_view import table

ARMS = ("control", "rising")
METRICS = dict(log_loss="Log loss", relative_loss="Relative loss")
CAPS = (4096, 10000, 60000)


def verify(data, report):
    expected = [(n, k) for n in CAPS for k in METRICS]
    rows = report["comparisons"]
    if (
        report["split"] != "development"
        or report["datasets"] != 5
        or [(r["context"], r["metric"]) for r in rows] != expected
    ):
        raise ValueError("unexpected context comparison")
    for r in rows:
        v = r["by_dataset"]
        if len(v) != 5 or not all(math.isfinite(x) for x in v):
            raise ValueError("invalid context differences")
        counts = [sum(x < 0 for x in v), v.count(0.0), sum(x > 0 for x in v)]
        held = [fmean(v[:i] + v[i + 1 :]) for i in range(len(v))]
        if (
            not all(0 <= r[k] < math.inf for k in ARMS)
            or not math.isclose(r["rising"] - r["control"], r["delta"], abs_tol=1e-10)
            or not math.isclose(fmean(v), r["delta"], abs_tol=1e-10)
            or counts != [r[k] for k in ("better", "tied", "worse")]
            or [min(held), max(held)] != r["drop_one"]
        ):
            raise ValueError("context differences disagree")
    for arm in ARMS:
        last = data[arm]["reference"][-1]
        point = dict(
            arm=arm,
            tables=int(last["tables"]),
            weights=last["weights_sha256"],
            snapshot=last["snapshot_sha256"],
        )
        if point["tables"] != 1_000_000 or point != report["models"][arm]:
            raise ValueError("different rehearsal endpoint")
        end = [q for q in data[arm]["transfer"] if q["stage"] == q["scope"] == "C"]
        if (
            len(end) != 1
            or end[0]["weights"] != point["weights"]
            or int(end[0]["datasets_at_cap"]) != 5
            or not math.isclose(rows[-1][arm], float(end[0]["at_cap"]), abs_tol=1e-7, rel_tol=1e-6)
        ):
            raise ValueError("60k comparison differs from final review")


def section(data, report):
    verify(data, report)
    labels = ["Context", "Score", "Control", "Rising", "Difference", "Rising wins", "Omit any one"]
    body = []
    for r in report["comparisons"]:
        lo, hi = r["drop_one"]
        body.append(
            [
                f"{r['context']:,}",
                METRICS[r["metric"]],
                *[f"{r[k]:.5f}" for k in ARMS],
                f"{r['delta']:+.5f}",
                f"{r['better']}/5",
                f"[{lo:+.5f}, {hi:+.5f}]",
            ]
        )
    log = [r for r in report["comparisons"] if r["metric"] == "log_loss"]
    left, right = [log[-1][a] - log[0][a] for a in ARMS]
    return f"""<details id="same-five">
<summary>Do more labels help on the same five datasets?</summary>
<p>Use only the four binary and one multiclass datasets with 60,000 labels.
Keep the final weights and the same 128 questions per split. Start with
4,096 labeled rows and append rows in the same order. Give every dataset equal weight.</p>
{table(labels, body)}
<p>Moving from 4,096 to 60,000 labels changed mean log loss by {left:+.5f}
for the control and {right:+.5f} for the rising model. Lower is better.
Relative loss also reflects changes in the context constant.</p>
<p class="caption">The difference is rising minus control. The last column gives the range
of that difference when leaving out one dataset at a time. If the range spans
both signs, the direction depends on which datasets we include. The experiment measures
the effect of more labels at prediction time. The two training recipes differ
in several ways. Five classification datasets tell us little about long regression tasks.</p>
</details>"""


def all_datasets(data, report):
    """Show the change in the paired gap, keeping membership and questions fixed."""
    error = "invalid paired panel comparison"
    sizes = dict(binary=29, multiclass=7, regression=12, macro=48)
    if (
        report["split"] != "development"
        or report["datasets"] != 48
        or set(report["caps"]) != set("ABC")
    ):
        raise ValueError(error)
    endpoints = {}
    for arm in ARMS:
        last = data[arm]["reference"][-1]
        point = report["models"][arm]
        if (
            point
            != dict(
                arm=arm,
                tables=1_000_000,
                weights=last["weights_sha256"],
                snapshot=last["snapshot_sha256"],
            )
            or int(last["tables"]) != 1_000_000
        ):
            raise ValueError(error)
        grid = [row for row in data[arm]["transfer"] if row["stage"] == "C"]
        if len(grid) != 3 or any(row["weights"] != point["weights"] for row in grid):
            raise ValueError(error)
        endpoints[arm] = {row["scope"]: row for row in grid}

    def gap(s, task):
        column = "loss" if task == "macro" else task
        return float(endpoints["rising"][s][column]) - float(endpoints["control"][s][column])

    rows = []
    for s, cap in zip("ABC", CAPS, strict=True):
        cell = report["caps"][s]
        if cell["added"] != (0 if s == "A" else 29) or any(
            int(endpoints[a][s]["context_cap"]) != cap for a in ARMS
        ):
            raise ValueError(error)
        for task, raw, shift in zip(sizes, cell["gap"], cell["shift"], strict=True):
            values = [f"{cap:,}", task.title()]
            expected = gap(s, task)
            for record, target in ((raw, expected), (shift, expected - gap("A", task))):
                counts = [record[k] for k in ("better", "tied", "worse")]
                lo, hi = record["lower"], record["upper"]
                if (
                    record["task"] != task
                    or any(type(n) is not int or n < 0 for n in counts)
                    or sum(counts) != sizes[task]
                    or record["datasets"] != sizes[task]
                    or not -math.inf < lo <= hi < math.inf
                    or not math.isclose(record["delta"], target, abs_tol=2e-6)
                ):
                    raise ValueError(error)
                values.extend([f"{record['delta']:+.5f}", f"[{lo:+.5f}, {hi:+.5f}]"])
            if s == "A":
                values[-2:] = ["Baseline", "—"]
            rows.append([*values, f"{raw['better']}/{sizes[task]}"])
    labels = [
        "Label cap",
        "Task",
        "Rising − control",
        "95% interval",
        "Gap change vs 4k",
        "95% interval",
        "Rising wins",
    ]
    return f"""<details id="paired-caps">
<summary>Does the gap change with more labeled examples?</summary>
<p>Keep all 48 development datasets and both final models. The same 128 questions
appear in each split at every cap. A higher cap adds labels to 29 datasets.
The other 19 give identical inputs and contribute zero to the change.</p>
{table(labels, rows)}
<p>Read the gap as rising minus control on relative loss. A negative gap
favors rising. A negative <b>change</b> means that rising gained ground
relative to control when given more labels. It could still trail the
control. The final column counts datasets with a negative gap.</p>
<p class="caption">Macro gives each task equal weight. The intervals use
10,000 paired dataset resamples within tasks. Each resample keeps both
splits, both models and both context lengths together. These secondary
comparisons cannot isolate the effect of the training curriculum.</p></details>"""
