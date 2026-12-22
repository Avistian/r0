"""Count categorical predictors and large-table coverage from verified producer records."""

from collections import Counter, defaultdict

from released_view import table

TASKS = ("binary", "multiclass", "regression")
DIMENSIONS = ("tables", "features", "cells", "long_wide", "over_4096", "over_25000")


class Census:
    def __init__(self):
        self.by_stage = defaultdict(lambda: defaultdict(Counter))

    def observe(self, stage, records):
        """Pass the same records to the verifier that reconciles admitted and consumed slots."""
        for r in records:
            if r["section"] == "attempt" and r["status"] == "accepted":
                n, f, k, classes = (r[key] for key in ("rows", "width", "categories", "classes"))
                if (
                    not all(type(v) is int for v in (n, f, k, classes))
                    or not 1 <= n <= 60000
                    or not 1 <= f <= 512
                    or not 0 <= k <= f
                    or not (classes == 0 or classes >= 2)
                ):
                    raise ValueError("invalid exposure counts")
                task = {0: "regression", 2: "binary"}.get(classes, "multiclass")
                counts = self.by_stage[stage][task]
                large = n >= 25000 and f >= 256
                counts.update(
                    tables=1,
                    features=f,
                    categories=k,
                    categorical=int(k > 0),
                    cells=n * f,
                    cat_cells=n * k,
                    long_wide=int(large),
                    long_wide_cells=n * f if large else 0,
                    over_4096=int(n > 4096),
                    over_25000=int(n > 25000),
                )
            yield r

    def read(self, inventory, dimensions):
        summary = {k: Counter() for k in ("all", *TASKS)}
        message = "wrong exposure inventory"
        if not inventory or [r["stage"] for r in inventory] != list(self.by_stage):
            raise ValueError(message)
        for q, d in zip(inventory, dimensions, strict=True):
            grouped = self.by_stage[q["stage"]]
            total = Counter()
            for task in TASKS:
                if grouped[task]["tables"] != int(q[task]):
                    raise ValueError(message)
                total.update(grouped[task])
                summary[task].update(grouped[task])
            if (
                d["stage"] != q["stage"]
                or total["tables"] != int(q["tables"])
                or total["categorical"] != int(q["categorical"])
                or any(total[k] != int(d[k]) for k in DIMENSIONS)
            ):
                raise ValueError(message)
            summary["all"].update(total)
        return summary


def section(data):
    headings = [
        "Run",
        "Task",
        "Tables",
        "Any categorical",
        "Categorical columns",
        "Categorical cells",
        "Long + wide",
        "Share of cells¹",
    ]
    rows = []
    for arm in ("control", "rising"):
        for task in ("all", *TASKS):
            q = data[arm]["exposure_by_task"][task]
            rows.append(
                [
                    arm.title(),
                    task.title(),
                    f"{q['tables']:,}",
                    f"{q['categorical'] / q['tables']:.2%}",
                    f"{q['categories'] / q['features']:.2%}",
                    f"{q['cat_cells'] / q['cells']:.2%}",
                    f"{q['long_wide']:,}",
                    f"{q['long_wide_cells'] / q['cells']:.2%}",
                ]
            )
    return f"""<details id="exposure">
<summary>How many categorical predictors did the learner see?</summary>
<p>Count admitted training tables with at least one categorical predictor.
Then count all predictors marked categorical. For the cell share, multiply
each table’s categorical count by its height and divide the sum by the total
number of predictor cells. Each cell belongs to one column, even when its
value is missing.</p>
{table(headings, rows)}
<p class="caption">¹ The final column measures the share of predictor cells
in tables with at least 25,000 rows and 256 predictors. It shows how much
input a few large tables can contribute. It does not measure FLOPs or
gradient weights. The count excludes rejected and unused inputs.</p>
</details>"""
