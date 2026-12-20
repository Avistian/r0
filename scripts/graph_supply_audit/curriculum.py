"""Expand the proposed 50M inventory on CPU without generating data or training.

A window digest covers the proposed shapes and addresses. A learner receipt
must still cover the realized order, grants, refusals and prepared tensors.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from graph_supply import campaign, curriculum, demand, observation, relay, strata, variable_pool

from . import report


def inventory(layout):
    first = 0
    rows = []
    for stage, cap, count in zip("ABC", demand.STAGES, layout.counts, strict=True):
        if stage == "A":
            quotas = strata.quotas(count)
            cls = sum(v for (_, k, _), v in quotas.items() if k)
            equal = 13 * (count // 200)
        else:
            cls = 135 * (count // 200)
            equal = 0
        rows.append(
            dict(
                stage=stage,
                cap=cap,
                first=first,
                end=first + count,
                seed_begin=campaign.start(first),
                seed_end_exclusive=campaign.start(first + count),
                tables=count,
                classification=cls,
                regression=count - cls,
                equal=equal,
            )
        )
        first += count
    return rows


def validate(rows, seed):
    try:
        layout = curriculum.Layout(tuple(int(r["tables"]) for r in rows), seed)
        for expected, record in zip(inventory(layout), rows, strict=True):
            if any(str(record[k]) != str(v) for k, v in expected.items()):
                raise ValueError("unmatched address range")
        return layout
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("invalid curriculum inventory") from exc


def measure(window, *, recipe="C1024", balanced=False, measured=False, screened=False):
    return measure_chain(
        (window,), recipe=recipe, balanced=balanced, measured=measured, screened=screened
    )[0]


def measure_chain(windows, *, recipe, balanced=False, measured=False, screened=False):
    """Expand the feeder's actual series, preserving window and group boundaries."""
    series = relay.Series(
        tuple(
            w.case(recipe=recipe, balanced=balanced, measured=measured, screened=screened)
            for w in windows
        )
    )
    begin = 0
    results = []
    for window, case, end in zip(windows, series.cases, series.ends, strict=True):
        results.append(_measure(window, case, series.groups[begin:end], recipe))
        begin = end
    return results


def _measure(window, case, groups, recipe):
    """Independently check the transfer and model envelopes."""
    shape_sha256 = window.identity(
        groups,
        recipe=recipe,
        balanced=isinstance(case, variable_pool.BalancedTall),
        measured=hasattr(case, "batch_version"),
        screened=isinstance(case, variable_pool.Screened),
    )
    cap = getattr(case, "cap", 4096)
    role = case.role
    roles = [role(i) for i in range(case.count)]
    counts = dict(
        tables=case.count,
        classification=sum(bool(k) for _, k, _ in roles),
        regression=sum(not k for _, k, _ in roles),
        binary=sum(k == 2 for _, k, _ in roles),
        rare=sum(tag == "rare" for _, _, tag in roles),
        equal=sum(g == "equal" for g, _, _ in roles),
        groups=len(groups),
        rows=0,
        features=0,
        cells=0,
        flops=0,
        rows_ge_1024=0,
        rows_ge_2048=0,
        above_4096=0,
        above_25000=0,
        width_ge_128=0,
        width_ge_256=0,
        width_512=0,
        rows_ge_2048_width_ge_256=0,
        difficult_equal=0,
        recompute_tables=0,
        estimated_under_65=0,
        estimated_above_72=0,
    )
    if hasattr(case, "batch_version"):
        counts["first_block_tables"] = 0
    maxima = dict(max_rows=0, max_width=0, max_batch=0, max_page_bytes=0, max_estimated_gib=0)
    for g in groups:
        n, f, b = g.rows, g.width, len(g.slots)
        c = demand.context_size(n)
        if not (64 <= n <= cap and 1 <= f <= 512 and 1 <= b <= case.capacity(n, f)):
            raise ValueError("shape outside declared envelope")
        labels = {bool(roles[slot][1]) for slot in g.slots}
        if len(labels) != 1:
            raise ValueError("mixed specialists")
        cls = labels.pop()
        p = case.schedule(g).balanced()
        page = n * b * (4 * f + 8)
        if page > case.page_bytes or not 1 <= p.row_tile <= 65535 or p.batch != b:
            raise ValueError("invalid page or attention tile")
        if cls:
            counts["difficult_equal"] += sum(
                source == "equal" and k > 2 and (n < 32 * k or n < 2 * f)
                for source, k, _ in (roles[i] for i in g.slots)
            )
        counts["rows"] += n * b
        counts["features"] += f * b
        counts["cells"] += n * f * b
        counts["flops"] += 3 * demand.batch_forward_flops(n, f, c, cls, b, p.options()["schedule"])
        counts["rows_ge_1024"] += b * (n >= 1024)
        counts["rows_ge_2048"] += b * (n >= 2048)
        counts["above_4096"] += b * (n > 4096)
        counts["above_25000"] += b * (n > 25000)
        counts["width_ge_128"] += b * (f >= 128)
        counts["width_ge_256"] += b * (f >= 256)
        counts["width_512"] += b * (f == 512)
        counts["rows_ge_2048_width_ge_256"] += b * (n >= 2048 and f >= 256)
        counts["recompute_tables"] += b * p.recompute
        if getattr(p, "checkpoint_first", False):
            counts["first_block_tables"] += b
        counts["estimated_under_65"] += b * (p.peak_gib < 65)
        counts["estimated_above_72"] += b * (p.peak_gib > 72)
        for key, value in zip(maxima, (n, f, b, page, p.peak_gib), strict=True):
            maxima[key] = max(maxima[key], value)
    return dict(
        stage=window.stage,
        index=window.index,
        first=window.first,
        seed=window.seed,
        shape_sha256=shape_sha256,
        workers=case.workers,
        **counts,
        **maxima,
    )


def summarize(layout, rows):
    if [(r["stage"], r["seed"], r["index"], r["first"], r["tables"]) for r in rows] != [
        (w.stage, w.seed, w.index, w.first, w.count) for w in layout.windows()
    ]:
        raise ValueError("expected complete ordered inventory")
    result = []
    for stage in inventory(layout):
        items = [r for r in rows if r["stage"] == stage["stage"]]
        workers = {item["workers"] for item in items}
        if len(workers) != 1:
            raise ValueError("inconsistent worker count")
        summary = dict(workers=workers.pop())
        for key in items[0]:
            if key not in ("stage", "index", "first", "seed", "shape_sha256", "workers"):
                reduce = max if key.startswith("max_") else sum
                summary[key] = reduce(item[key] for item in items)
        if any(stage[k] != summary[k] for k in ("tables", "classification", "regression", "equal")):
            raise ValueError("incomplete curriculum inventory")
        fingerprint = hashlib.sha256("".join(item["shape_sha256"] for item in items).encode())
        result.append(
            dict(
                stage=stage["stage"],
                seed=items[0]["seed"],
                windows=len(items),
                plan_sha256=fingerprint.hexdigest(),
                **summary,
            )
        )
    return result


def build(
    path,
    out,
    seed,
    jobs,
    recipe="C1024",
    chain_width=1,
    later_width=1,
    *,
    balanced=False,
    measured=False,
    screened=False,
):
    if not 1 <= jobs <= 64:
        raise ValueError("worker count outside 1..64")
    with path.open() as stream:
        layout = validate(list(csv.DictReader(stream)), seed)
    out.mkdir(exist_ok=False, parents=True)
    chains = list(layout.chains(chain_width, later_width=later_width))
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool, (out / "windows.jsonl").open("x") as log:
        measure_one = partial(
            measure_chain, recipe=recipe, balanced=balanced, measured=measured, screened=screened
        )
        for i, part in enumerate(pool.map(measure_one, chains), 1):
            rows.extend(part)
            for record in part:
                print(json.dumps(record), file=log, flush=True)
            if i % 100 == 0 or i == len(chains):
                print(
                    f"stage=schedule chains={i}/{len(chains)} windows={len(rows)} "
                    f"tables={rows[-1]['first'] + rows[-1]['tables']}",
                    flush=True,
                )
    result = summarize(layout, rows)
    for row in result:
        row["recipe"] = recipe if row["stage"] == "A" else "C"
        if measured:
            row["batch_version"] = curriculum.measured_batches.VERSION
        if screened:
            row["quality_version"] = (
                variable_pool.Screened.quality_version if row["stage"] == "A" else "off"
            )
        if balanced:
            row["balance_version"] = (
                "stage-a" if row["stage"] == "A" else variable_pool.BalancedTall.balance_version
            )
    report._write(out, "schedule", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--recipe", choices=("C1024", "C128", observation.RECIPE), default="C1024")
    parser.add_argument("--chain-width", type=int, choices=curriculum.EARLY_WIDTHS, default=1)
    parser.add_argument("--later-width", type=int, choices=curriculum.LATER_WIDTHS, default=1)
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Require the same share of minority tasks in all stages",
    )
    parser.add_argument(
        "--measured",
        action="store_true",
        help="Use measured first-block sizes and 17 MiB Stage A pages",
    )
    parser.add_argument(
        "--screen",
        action="store_true",
        help="Exclude simple binary and two-level regression supports in C128M6",
    )
    args = parser.parse_args()
    build(
        args.inventory,
        args.out,
        args.seed,
        args.jobs,
        args.recipe,
        args.chain_width,
        args.later_width,
        balanced=args.balanced,
        measured=args.measured,
        screened=args.screen,
    )
