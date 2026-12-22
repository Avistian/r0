"""Audit production shapes without making a generator or GPU request."""

from graph_supply import demand, variable_pool

from . import plan


def row(w, digest):
    return dict(
        index=w.index,
        stage=w.stage,
        first=w.first,
        tables=w.count,
        seed=w.seed,
        shape_sha256=digest,
    )


def stage_rows(layout, stage, digests):
    windows = (w for w in layout.windows() if w.stage == stage)
    return [row(w, mark) for w, mark in zip(windows, digests, strict=True)]


def measure(layout, w):
    case = layout.case(w)
    variable_pool.check_resources(case)
    batches = case.series()
    role = case.role
    record = row(w, w.identity(batches, **plan.POLICY))
    exact = flops = cells = rows = columns = cheap = wide = long_wide = equal = classification = 0
    over4 = over25 = over50 = exact_work = 0
    peak = max_batch = 0
    for g in batches:
        policy = case.schedule(g).balanced()
        n, f, b = g.rows, g.width, len(g.slots)
        if (
            b != policy.batch
            or not 0 < policy.peak_gib <= 72
            or b * n * (4 * f + 8) > case.page_bytes
        ):
            raise ValueError(f"unqualified batch in window {w.index}")
        head = bool(role(g.slots[0])[1])
        for i in g.slots:
            family, classes, _ = role(i)
            equal += family == "equal"
            if bool(classes) != head:
                raise ValueError("mixed specialists")
        work = 3 * demand.batch_forward_flops(
            n, f, demand.context_size(n), head, b, policy.options()["schedule"], profile="paper"
        )
        flops += work
        classification += b * head
        max_batch = max(max_batch, b)
        peak = max(peak, policy.peak_gib)
        cells += b * n * f
        rows += b * n
        columns += b * f
        over4 += b * (n > 4096)
        over25 += b * (n > 25000)
        over50 += b * (n > 50000)
        wide += b * (f >= 256)
        long_wide += b * (n >= 25000 and f >= 256)
        cheap += b * (n <= 1024 and f <= 64)
        if (n, f) == (60000, 512):
            exact += b
            exact_work += work
    if equal != (13 * (w.count // 200) if w.stage == "A" else 0) or exact < len(layout.anchors(w)):
        raise ValueError("incorrect source or maximum shape count")
    return dict(
        **record,
        classification=classification,
        regression=w.count - classification,
        equal=equal,
        batches=len(batches),
        max_batch=max_batch,
        predicted_peak_gib=peak,
        rows=rows,
        features=columns,
        cells=cells,
        cheap=cheap,
        wide=wide,
        long_wide=long_wide,
        over_4096=over4,
        over_25000=over25,
        over_50000=over50,
        exact=exact,
        flops=flops,
        exact_flops=exact_work,
    )
