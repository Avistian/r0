"""What reached the learner, weighted by tables, cells and measured model seconds."""

import math
from bisect import bisect_left
from collections import Counter
from itertools import accumulate, pairwise, product

from graph_supply import demand

ROW_BOUNDS = (0, 512, 1024, 2048, 4096, 10000, 25000, 50000, 60000)
WIDTH_BOUNDS = (0, 16, 32, 64, 128, 255, 512)


def median(histogram):
    """Integer ranks count examples. A microbatch of 200 contributes 200 ranks."""
    keys = sorted(histogram)
    ends = list(accumulate(histogram[k] for k in keys))
    left = keys[bisect_left(ends, (ends[-1] + 1) // 2)]
    right = keys[bisect_left(ends, ends[-1] // 2 + 1)]
    return (left + right) / 2


def summarize(stage, updates):
    ceiling = demand.STAGES["ABC".index(stage)]
    bins = {
        (n, f): dict(
            stage=stage,
            row_low=lo + 1,
            row_high=n,
            width_low=start + 1,
            width_high=f,
            tables=0,
            cells=0,
            model_s=0.0,
        )
        for (lo, n), (start, f) in product(pairwise(ROW_BOUNDS), pairwise(WIDTH_BOUNDS))
        if n <= ceiling
    }
    totals, height, width = Counter(), Counter(), Counter()
    for r in updates:
        n, f, b, seconds = r["rows"], r["width"], r["count"], r["model_s"]
        if not (
            all(type(x) is int for x in (n, f, b))
            and 1 <= n <= ceiling
            and 1 <= f <= 512
            and b > 0
            and 0 < seconds < math.inf
        ):
            raise ValueError("invalid training shape or model time")
        row = bins[
            ROW_BOUNDS[bisect_left(ROW_BOUNDS, n)], WIDTH_BOUNDS[bisect_left(WIDTH_BOUNDS, f)]
        ]
        row["tables"] += b
        row["cells"] += n * f * b
        row["model_s"] += seconds
        height[n] += b
        width[f] += b
        totals.update(
            tables=b,
            rows=n * b,
            features=f * b,
            cells=n * f * b,
            context_rows=demand.context_size(n) * b,
            over_1024=b * (n > 1024),
            over_4096=b * (n > 4096),
            over_10000=b * (n > 10000),
            over_25000=b * (n > 25000),
            over_50000=b * (n > 50000),
            width_512=b * (f == 512),
            wide=b * (f >= 256),
            long_wide=b * (n >= 25000 and f >= 256),
            at_cap=b * (n == ceiling and f == 512),
        )
    if not totals["tables"]:
        raise ValueError("empty shape census")
    return dict(
        stage=stage,
        **totals,
        median_rows=median(height),
        median_width=median(width),
        mean_rows=totals["rows"] / totals["tables"],
        mean_width=totals["features"] / totals["tables"],
        mean_cells=totals["cells"] / totals["tables"],
    ), list(bins.values())
