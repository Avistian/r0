"""Distinguish hard decisions and confidence on the same development splits."""

import math

from released_view import table

LABELS = {
    "15k-36701": "15k · 36701",
    "15k-36702": "15k · 36702",
    "control": "Control",
    "rising": "Rising",
}


def support(rows):
    return {
        (r["number"], r["split"]): (r["identity"], r["imbalanced"])
        for r in rows
        if r["task"] == "binary"
    }


def describe(rows):
    group = [r for r in rows if r["task"] == "binary"]
    message = "need unique binary splits and both query classes"
    if not group or len(group) != len(support(group)):
        raise ValueError(message)
    for r in group:
        lo, hi = r["minority_recall"], r["majority_recall"]
        if (
            any(x is None or not 0 <= x <= 1 for x in (lo, hi, r["auc"]))
            or r["constant_choice"] != ((lo, hi) in ((0, 1), (1, 0)))
            or not 0 < r["constant_brier"] <= 2
            or not 0 <= r["brier"] <= 2
            or not 0 < r["constant_loss"] < math.inf
            or not 0 <= r["log_loss"] < math.inf
        ):
            raise ValueError(message)
    hard = [r for r in group if r["constant_choice"]]
    major = [r for r in hard if r["majority_recall"] == 1]
    return dict(
        splits=len(group),
        imbalanced=sum(r["imbalanced"] for r in group),
        constant=len(hard),
        majority=len(major),
        rare=sum(r["imbalanced"] for r in major),
        zero_recall=sum(r["minority_recall"] == 0 for r in group),
        ranked=sum(r["auc"] > 0.5 for r in major),
        lower_loss=sum(r["log_loss"] < r["constant_loss"] for r in major),
        lower_brier=sum(r["brier"] < r["constant_brier"] for r in major),
    )


def measure(data, control, rising):
    from rehearsal import compare, curve

    summaries = {}
    shared = None
    for name in LABELS:
        [anchor] = [
            r for r in data["anchors"] if r["arm"] == name and r["tables"] in ("", "1000000")
        ]
        ref = None
        if name.startswith("15k-"):
            folder = control / "previous" / name[4:]
        else:
            ref = data[name]["reference"][-1]
            root = control if name == "control" else rising
            folder = curve.location(root, ref["stage"], int(ref["stage_tables"]))
        scores, rows = compare.observation(folder, name, ref)
        if any(scores[k] != anchor[k] for k in ("panel", "weights")) or any(
            not math.isclose(scores[k], float(anchor[k]))
            for k in (
                "binary_auc",
                "minority_recall",
                "majority_recall",
                "imbalanced_recall",
                "constant_classifier_splits",
            )
        ):
            raise ValueError("unmatched endpoint decisions")
        group = support(rows)
        if len(group) != 58 or (shared is not None and shared != group):
            raise ValueError("different binary splits")
        shared = group
        summaries[name] = describe(rows)
    return summaries


def section(items):
    head = [
        "Model",
        "Zero recall",
        "One class",
        "Only majority",
        "Also imbalanced",
        "AUC > ½",
        "Lower log loss",
        "Lower Brier",
    ]
    fields = ("zero_recall", "constant", "majority", "rare", "ranked", "lower_loss", "lower_brier")
    rows = [[label, *[items[arm][k] for k in fields]] for arm, label in LABELS.items()]
    count = items["control"]["imbalanced"]
    return f"""<details id="decisions"><summary>Why can AUC look good when recall is zero?</summary>
<p>Suppose two queries have minority probabilities 0.40 and 0.05. Only the
first belongs to the minority. The model ranks them correctly but predicts
the majority twice. Recall for the minority is zero.</p>
<p>Count 58 binary splits across 29 datasets. Both classes occur in every query
set. In {count} splits the minority accounts for less than 20% of the labeled
context. A split can miss every minority case while producing false alarms,
so zero recall alone does not mean all decisions were identical.</p>
{table(head, rows)}
<p class="caption">Read the final four columns within the majority-only group
in each row. Count how many of those splits have imbalanced contexts,
how many beat chance on ranking and how many beat context class frequencies
on each loss. These groups can differ across models. We use the original
highest-probability choice throughout. No threshold was selected on these data.</p>
</details>"""
