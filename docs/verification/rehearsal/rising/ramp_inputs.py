"""Join the sealed shape replay and producer clocks in coarse periods before repricing."""

import math
from collections import Counter
from itertools import pairwise

from graph_supply import demand
from model_capacity import repack
from ramp_budget import EXPOSURE, clocks, proposals


def cutpoints(hosts, total):
    """Snap approximate quartiles to the end of real worker calls."""
    ends = [0]
    for h in hosts:
        if h["start"] != ends[-1] or h["tables"] <= 0 or h["end"] - h["start"] != h["tables"]:
            raise ValueError("unmatched producer call")
        ends.append(h["end"])
    cuts = [min(ends, key=lambda e: abs(e - i * total / 4)) for i in range(5)]
    if len(set(cuts)) != 5 or cuts[-1] != total or ends[-1] != total:
        raise ValueError("incomplete ramp")
    return cuts


def observed(window, groups, steps, offset):
    work = repack(groups)
    n = work["tables"]
    if (
        len(groups) != int(window["batches"])
        or n != int(window["tables"])
        or int(window["end"]) - int(window["start"]) != n
        or len(steps) != 2
        or sum(int(q["tables"]) for q in steps) != n
        or any(
            q["stage"] != window["stage"] or int(q["through"]) != offset + int(window["end"])
            for q in steps
        )
    ):
        raise ValueError("unmatched phase or optimizer")
    active = float(window["active_s"])
    totals = Counter(
        tables=n,
        steps=sum(int(z["steps"]) for z in steps),
        active_s=active,
        wait_s=active * float(window["wait_fraction"]),
        paper_work=work["paper_work"],
        rows=work["rows"],
        cells=work["cells"],
    )
    for _, r, f, b in groups:
        totals.update(
            features=b * f,
            cheap=b * (r <= 1024 and f <= 64),
            wide=b * (f >= 256),
            over_4096=b * (r > 4096),
            over_25000=b * (r > 25000),
            over_50000=b * (r > 50000),
            long_wide=b * (r >= 25000 and f >= 256),
        )
    for k, key in (("features", "mean_width"), ("rows", "mean_rows"), ("cells", "mean_cells")):
        if not math.isclose(totals[k], n * float(window[key]), rel_tol=1e-10):
            raise ValueError("changed phase shapes")
    return totals


def periods(stage, records, packet, windows, *, offset, mfu, rate, flat=False):
    """Reconcile the periods against stage totals in the audited reports."""
    i = "ABC".index(stage)
    time = records["timings"][i]
    sizes = records["dimensions"][i]
    inv = records["inventory"][i]
    if not all(q["stage"] == stage for q in (time, sizes, inv)):
        raise ValueError("unexpected curriculum stage")
    target = int(time["tables"])
    workers = int(time["workers"])
    if workers != (61 if stage == "A" else 60) or int(sizes["at_cap"]):
        raise ValueError("unexpected producer count or original full-shape training")
    overhead, paid = clocks(time, records["reviews"])

    def collect(key):
        return [r for r in records[key] if r["stage"] == stage]

    hosts = collect("hosts")
    cuts = [0, target] if flat else cutpoints(hosts, target)
    parts = [Counter() for _ in cuts[:-1]]
    for host in hosts:
        k = next(i for i, edge in enumerate(cuts[1:]) if host["end"] <= edge)
        if host["start"] < cuts[k]:
            raise ValueError("producer clock straddles a ramp period")
        parts[k].update(supply_s=host["cpu_s"] / workers)
    history = collect("training")
    actual = collect("windows")
    if len(history) != 2 * len(actual):
        raise ValueError("wrong number of optimizer records")
    cursor = 0
    for j, (row, plan) in enumerate(zip(actual, windows, strict=True)):
        if cursor != int(row["start"]) or plan["start"] != offset + cursor:
            raise ValueError("different window order")
        block = observed(row, plan["batches"], history[2 * j : 2 * j + 2], offset)
        k = next(i for i, edge in enumerate(cuts[1:]) if cursor < edge)
        parts[k].update(block)
        cursor += block["tables"]
    values = sum(parts, Counter())
    if (
        cursor != target
        or packet["tables"] != target
        or packet["paper_work"] != values["paper_work"]
        or any(values[k] != int(sizes[k]) for k in EXPOSURE if k != "cheap")
        or not math.isclose(values["supply_s"], target / float(time["capacity_tps"]), rel_tol=1e-8)
        or any(
            not math.isclose(values[k], float(time[k]), rel_tol=1e-8)
            for k in ("active_s", "wait_s")
        )
        or values["steps"] != int(inv["classification_steps"]) + int(inv["regression_steps"])
    ):
        raise ValueError("phase accounting disagrees with sealed stage")
    rows = []
    for block, (a, b) in zip(parts, pairwise(cuts), strict=True):
        if block["tables"] != b - a:
            raise ValueError("wrong period boundary")
        rows.append(
            dict(
                stage=stage,
                start=a,
                end=b,
                rate=rate,
                ratio=records["charges"]["ratio"],
                mfu=mfu,
                overhead_s=overhead * (b - a) / target,
                paper_peak_s=block["paper_work"] / demand.PEAK,
                **{
                    key: block[key]
                    for key in ("tables", *EXPOSURE, "steps", "active_s", "wait_s", "supply_s")
                },
            )
        )
    return rows, paid


def measure(data, packets, shapes, prior, rate):
    """Use the same observed costs as the historical comparison. No promotion or spending."""
    inputs = {}
    waits = []
    for arm, packet, index in zip(("control", "rising"), packets, shapes, strict=True):
        records = data[arm]
        if packet["arm"] != arm or not 0 < records["charges"]["ratio"] < math.inf:
            raise ValueError("unmatched billing or model")
        offset = 0
        inputs[arm] = {}
        for s, (bound, earlier) in zip("ABC", prior, strict=True):
            if s != bound["stage"] or s != earlier["stage"]:
                raise ValueError("earlier worker has different stages")
            rows, waiting = periods(
                s,
                records,
                packet["stages"][s],
                index[s]["windows"],
                offset=offset,
                mfu=float(earlier["mfu_pct"]) / 100,
                rate=rate,
                flat=arm == "control",
            )
            inputs[arm][s] = rows
            offset += sum(row["tables"] for row in rows)
            waits.append(
                dict(
                    arm=arm,
                    stage=s,
                    seconds=waiting,
                    worker=rate * waiting,
                    bill=rate * waiting * records["charges"]["ratio"],
                )
            )
        if offset != 1_000_000:
            raise ValueError("missing rehearsal tables")
    exact = prior[-1][0]
    if int(exact["width"]) != 512 or int(exact["rows"]) != 60000 or int(exact["tables"]) != 30:
        raise ValueError("changed 60k boundary measurement")
    return inputs, waits, float(exact["seconds"]) / int(exact["tables"])


def replay(root, packet):
    """Match every microbatch to the original frozen plan, including the specialist."""
    import hashlib
    import json

    from rehearsal import budget, plan, rising

    if budget.RISING:
        raise ValueError("use default control environment for two-run comparison")
    result = json.loads((root / "shape_index.json").read_bytes())
    use_rising = packet["arm"] == "rising"
    for s in "ABC":
        raw = (root / (s + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != packet["stages"][s]["inventory"]:
            raise ValueError("changed stage shape inventory")
        original = [w for w in rising.windows() if w.stage == s] if use_rising else plan.selected(s)
        for w, proof, item in zip(original, json.loads(raw), result[s]["windows"], strict=True):
            c = rising.case(w) if use_rising else plan.case(w)
            groups = c.series()
            if proof["shape_sha256"] != w.identity(groups, **plan.POLICY):
                raise ValueError("unapproved phase inventory")
            batches = [
                [int(bool(c.role(g.slots[0])[1])), g.rows, g.width, len(g.slots)] for g in groups
            ]
            if batches != item["batches"]:
                raise ValueError("different rehearsal microbatches")
    return result


def generate(data, packets, roots, dest):
    import csv

    from model_view import PRIOR, archived
    from rehearsal.price_run import RATE

    if not packets or len(packets) != 2:
        raise ValueError("both capacity inventories required")
    if any(data[arm]["charges"]["ratio"] is None for arm in ("control", "rising")):
        raise ValueError("waiting for both posted cost windows")
    indices = [replay(root, packet) for root, packet in zip(roots, packets, strict=True)]
    inputs, waits, seconds = measure(data, packets, indices, archived(PRIOR), RATE)
    result = proposals(inputs, seconds)
    dest.mkdir(exist_ok=False)

    def write(name, rows):
        with (dest / (name + ".csv")).open("x", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            out.writeheader()
            out.writerows(rows)

    write(
        "periods",
        [
            dict(arm=name, **row)
            for name, stages in inputs.items()
            for group in stages.values()
            for row in group
        ],
    )
    write("reviews", waits)
    write(
        "options",
        [
            dict(
                **{r["stage"]: r["tables"] for r in item["stages"]},
                **{k: v for k, v in item.items() if k != "stages"},
            )
            for item in result
        ],
    )
    write(
        "stages",
        [
            dict(law=item["law"], **{r["stage"]: r["tables"] for r in item["stages"]}, **q)
            for item in result
            for q in item["stages"]
        ],
    )
    return dict(results=result, waits=waits, seconds=seconds)
