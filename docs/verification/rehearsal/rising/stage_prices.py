"""Price alternate stage allocations with one full exit per stage and a fixed check cadence."""

import math


def feasibility(costs, ratio, budget, efficiency):
    """What constant model-only utilization would fit at the measured supply rates?"""
    if (
        len(costs) != 3
        or not 0 < efficiency <= 1
        or not 0 < budget < math.inf
        or (ratio is not None and not 0 < ratio < math.inf)
    ):
        raise ValueError("invalid price scenario")
    stages = []
    overhead = 0.0
    for row in costs:
        peak = float(row["at_30_usd"]) * 0.30
        cpu = float(row["supply_floor_usd"])
        extra = float(row["budgeted_worker_usd"]) - float(row["active_usd"])
        if not (0 < peak < math.inf and 0 < cpu < math.inf and 0 <= extra < math.inf):
            raise ValueError("invalid price input")
        stages.append((peak, cpu))
        overhead += extra

    def phase(rate):
        return sum(max(gpu / rate, cpu) for gpu, cpu in stages)

    minimum = None
    if ratio is not None and ratio * (overhead + phase(1)) <= budget:
        left, right = 0.0, 1.0
        for _ in range(60):
            mid = (left + right) / 2
            if ratio * (overhead + phase(mid)) > budget:
                left = mid
            else:
                right = mid
        minimum = right
    return dict(
        budget=budget,
        efficiency=efficiency,
        compute=sum(x for x, _ in stages) / efficiency,
        overlap=phase(efficiency),
        overhead=overhead,
        billed=None if ratio is None else ratio * (overhead + phase(efficiency)),
        break_even=minimum,
    )


def reweight(costs, targets, ratio):
    """Hold stage speed and the worker setup cadence fixed when changing stage counts."""
    if sum(targets) != sum(int(r["target"]) for r in costs):
        raise ValueError("invalid allocation scenario")
    return _quote(costs, targets, ratio)


def _quote(costs, targets, ratio):
    error = "invalid allocation scenario"
    if (
        [r["stage"] for r in costs] != list("ABC")
        or len(targets) != 3
        or any(type(n) is not int or n < 1 for n in targets)
        or (ratio is not None and not 0 < ratio < math.inf)
    ):
        raise ValueError(error)
    stages = []
    checks = 0
    for row, n in zip(costs, targets, strict=True):
        base = int(row["target"])
        observed = int(row["observed"])
        steps = int(row["observed_steps"])
        active = float(row["active_s"])
        usd = float(row["active_usd"])
        fast = float(row["fast_check_s"])
        final = float(row["exit_s"])
        if (
            min(base, observed, steps) < 1
            or steps > observed
            or not all(0 < x < math.inf for x in (active, usd, fast, final))
        ):
            raise ValueError(error)
        rate = usd / active
        old = base * steps // (5000 * observed)
        new = n * steps // (5000 * observed)
        repeat = float(row["budgeted_worker_usd"]) - rate * (final + old * fast)
        if int(row["projected_checks"]) != old or not usd <= repeat < math.inf:
            raise ValueError(error)
        stages.append(repeat * n / base + rate * (final + new * fast))
        checks += new
    worker = sum(stages)
    return dict(
        by_stage=stages,
        worker=worker,
        checks=checks,
        posted_estimate=None if ratio is None else ratio * worker,
    )


def ceiling(costs, ratio, budget):
    """Price a smaller run at the same stage speeds, rounded to 200-table blocks."""
    if ratio is None:
        return None
    target = [int(x["target"]) for x in costs]
    total = sum(target)
    if len(target) != 3 or total != 50_000_000 or not 0 < budget < math.inf:
        raise ValueError("invalid budget scenario")
    for n in range(total, 999_999, -100_000):
        tail = [200 * round(k * n / (200 * total)) for k in target[1:]]
        counts = [n - sum(tail), *tail]
        quote = _quote(costs, counts, ratio)
        bill = quote["posted_estimate"]
        if bill <= budget:
            return dict(counts=counts, bill=bill, checks=quote["checks"])
    raise ValueError("no run of at least one million fits")


def coverage(costs, sizes, ratio):
    """What counts might 50M include as the combined B and C share varies at 7 to 3?"""
    keys = ("over_4096", "over_25000", "over_50000")
    if len(sizes) != 3 or len(costs) != 3:
        raise ValueError("invalid stage coverage")
    for s, row, price in zip("ABC", sizes, costs, strict=True):
        n = int(row["tables"])
        u, v, w = (int(row[k]) for k in keys)
        if not (
            row["stage"] == s == price["stage"]
            and n == int(price["observed"]) > 0
            and 0 <= w <= v <= u <= n
            and (s != "A" or u == 0)
            and (s == "C" or v == 0)
        ):
            raise ValueError("invalid stage coverage")
    options = []
    for i in range(1, 101):
        counts = [50_000_000 - 50_000 * i, 35_000 * i, 15_000 * i]
        quote = reweight(costs, counts, ratio)
        expected = {
            k: round(
                sum(n * int(q[k]) / int(q["tables"]) for n, q in zip(counts, sizes, strict=True))
            )
            for k in keys
        }
        options.append(
            dict(
                counts=counts,
                checks=quote["checks"],
                posted_estimate=quote["posted_estimate"],
                **expected,
            )
        )
    return options
