"""Build the separate historical single-view section from verified endpoint scores."""

import math
from statistics import fmean

TREE = "0e38212f586eae6faf6f71f2317797f877b75802fab30149ff49e9f986b354f1"
OFFICIAL = "573f6b63f5ef5f045dd791c2722db6980548fb437b2b6b43a05a071f8573cb2c"
TASKS = ("binary", "multiclass", "regression")
NAMES = dict(tree="Boosted tree", released="Released TabICLv2", control="Control", rising="Rising")


def first_places(ranks, comparisons):
    """Check sole winners and ties at both resolutions before printing their counts."""
    sizes = dict(binary=(29, 26080), multiclass=(7, 5060), regression=(12, 9697))
    message = "invalid first place counts"
    tasks = ranks.get("task") if isinstance(ranks, dict) else None
    if not isinstance(tasks, dict) or set(tasks) != set(TASKS):
        raise ValueError(message)
    for row, (tables, queries) in [
        (ranks, (48, 40837)),
        *((tasks[t], sizes[t]) for t in TASKS),
    ]:
        if not isinstance(row, dict):
            raise ValueError(message)
        wins = row.get("wins")
        if (
            type(row.get("tables")) is not int
            or type(row.get("queries")) is not int
            or row["tables"] != tables
            or row["queries"] != queries
            or not isinstance(wins, dict)
            or set(wins) != set(NAMES)
            or any(type(n) is not int or n < 0 for n in [row.get("ties"), *wins.values()])
            or sum(wins.values()) + row["ties"] != tables
        ):
            raise ValueError(message)
    total = ranks["wins"]
    for i, name in enumerate(NAMES):
        if total[name] != sum(tasks[t]["wins"][name] for t in TASKS):
            raise ValueError(message)
        for prior in list(NAMES)[:i]:
            pair = comparisons[name + "_minus_" + prior]
            if total[name] > pair["better"] or total[prior] > pair["worse"]:
                raise ValueError(message)


def verify(data, report):
    if (
        report["split"] != "development"
        or report["diagnostic_only"] is not True
        or report["queries"] != 40837
        or report["sources"] != dict(tree=TREE, released=OFFICIAL)
    ):
        raise ValueError("wrong development reference")
    for arm in ("control", "rising"):
        q = data[arm]["reference"][-1]
        point = dict(
            arm=arm,
            weights=q["weights_sha256"],
            snapshot=q["snapshot_sha256"],
            tables=int(q["tables"]),
        )
        if point["tables"] != 1_000_000 or point != report["models"][arm]:
            raise ValueError("different rehearsal endpoint")
    scores = report["scores"]
    for i, name in enumerate(NAMES):
        r = scores[name]
        grouped = [r["task"][t] for t in TASKS]
        if (
            r["tables"] != 48
            or set(r["task"]) != set(TASKS)
            or not all(-1 <= v <= 1 for v in grouped)
            or not math.isclose(fmean(grouped), r["macro"], abs_tol=1e-10)
            or type(r["wins_simple"]) is not int
            or not 0 <= r["wins_simple"] <= 48
        ):
            raise ValueError("invalid skill summary")
        for prior in list(NAMES)[:i]:
            e = report["comparisons"][name + "_minus_" + prior]
            counts = [e[k] for k in ("better", "tied", "worse")]
            lo, hi = e["interval"]
            if (
                not math.isclose(r["macro"] - scores[prior]["macro"], e["gain"], abs_tol=1e-10)
                or not -2 <= lo <= hi <= 2
                or any(type(v) is not int or v < 0 for v in counts)
                or sum(counts) != 48
            ):
                raise ValueError("unmatched historical comparison")
    if "ranks" in report:
        first_places(report["ranks"], report["comparisons"])


def table(head, rows):
    cols = "".join(f'<th scope="col">{s}</th>' for s in head)
    body = "".join(
        f'<tr><th scope="row">{first}</th>' + "".join(f"<td>{x}</td>" for x in rest) + "</tr>"
        for first, *rest in rows
    )
    return (
        '<div class="scroller" tabindex="0"><table><thead><tr>'
        + cols
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def section(data, report):
    """Render fixed labels and numeric fields only. Keep the two query grids separate."""
    verify(data, report)
    heading = ["Predictor", "Binary", "Multiclass", "Regression", "Task mean", "Beat constant"]
    ranks = report.get("ranks")
    placement = ""
    if ranks is not None:
        heading.extend(["Sole first", "Binary / multi / reg."])
        placement = (
            " Sole first counts datasets where the predictor beat all three others. "
            "The breakdown follows the order of the three tasks. "
            f"The count of ties for first place is {ranks['ties']}."
        )
    readings = []
    effects = []
    for i, (name, label) in enumerate(NAMES.items()):
        r = report["scores"][name]
        readings.append(
            [
                label,
                *[f"{r['task'][t]:.4f}" for t in TASKS],
                f"{r['macro']:.4f}",
                f"{r['wins_simple']}/48",
            ]
        )
        if ranks is not None:
            wins = ranks["wins"][name]
            split = " / ".join(str(ranks["task"][t]["wins"][name]) for t in TASKS)
            readings[-1].extend([f"{wins}/48", split])
        for prior in list(NAMES)[:i]:
            e = report["comparisons"][name + "_minus_" + prior]
            lo, hi = e["interval"]
            effects.append(
                [
                    label + " − " + NAMES[prior],
                    f"{e['gain']:+.4f}",
                    f"[{lo:+.4f}, {hi:+.4f}]",
                    e["better"],
                    e["tied"],
                    e["worse"],
                ]
            )
    intervals = ["Difference", "Mean skill", "95% interval", "Better", "Tied", "Worse"]
    return f"""<details id="single-view"><summary>How close are we to released TabICLv2?</summary>
<p>For this separate test, return to the original 40,837 development queries.
Each predictor gets the same context labels, query rows and class order.
The 48 datasets are the same as above. Here each dataset has a single split,
with up to 3,072 labeled examples. Compare scores within this section only.</p>
{table(heading, readings)}
<p>Use the summed Brier score for classification and RMSE for regression.
The constant uses class frequencies or the mean of the context labels.
Compute (constant error − model error) / (constant error + model error)
for each dataset and average the three task means equally.{placement}
For the paired interval, draw whole datasets with replacement within each task
10,000 times. Positive differences favor the first predictor in a pair.</p>
{table(intervals, effects)}
<p class="caption">We checked the archived single-view predictions against their
digests and scored both final r0 models on the same inputs locally. The released
classifier uses temperature 0.9 and r0 uses 1. The boosted tree groups rare
categories on six datasets. Training history and preprocessing also differ.
These development results cannot isolate architecture or predict unseen test performance.</p>
</details>"""
