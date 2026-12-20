"""Exercise a Stage A cycle or three full windows without GPU or saved training rows.

Read every output and stream its digest plus every outcome to disk. A separate
pass reconciles the recorded groups and their source inventory. The consumer
runs as fast as inputs arrive. This is a CPU supply check only.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from graph_supply import (
    campaign,
    curriculum,
    demand,
    forest,
    graph,
    host_memory,
    input_replay,
    relay,
    routing,
)
from graph_supply import observation as obs
from graph_supply import variable_pool as pool

from . import report, variable
from .replay_resources import reference_series as reference_series


def validate(plan, workers, pages, *, recipe="C128", screened=False, measured=False):
    if recipe not in ("C128", obs.RECIPE):
        raise ValueError("unrecognized supply recipe")
    if type(workers) is not int or not 1 <= workers <= 61 or pages not in (64, 96):
        raise ValueError("invalid A resource envelope")
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    windows = next(layout.chains(3))
    opts = dict(recipe=recipe, screened=screened, measured=measured)
    original = [w.case(**opts) for w in windows]
    actual = tuple(replace(c, workers=workers, pages=pages) for c in original)
    series = relay.Series(actual)
    base = 0
    for w, end, receipt, target in zip(windows, series.ends, plan, original, strict=True):
        groups = series.groups[base:end]
        if (
            receipt["shape_sha256"] != w.identity(groups, **opts)
            or receipt["workers"] != target.workers
            or receipt["first"] != w.first
        ):
            raise ValueError("unmatched input plan")
        base = end
    return series


def cycle(recipe, workers, pages):
    """Reuse the first linked diagnostic's slot addresses as a control."""
    if (
        recipe not in ("C128", obs.RECIPE)
        or type(workers) is not int
        or not 1 <= workers <= 61
        or pages not in (64, 96)
    ):
        raise ValueError("invalid cycle")
    case = replace(pool.cases("linked")[0], workers=workers, pages=pages, recipe=recipe)
    return relay.Series((case,))


def grant_index(row, segments):
    index = row.get("segment", 0 if segments == 1 else None)
    if type(index) is not int or not 0 <= index < segments:
        raise ValueError("invalid grant segment")
    return index


def check_routing(r):
    """Derive the required score from the slot even when all routing fields are lost."""
    scored = any(k in r for k in ("routing_engine", "routing_rows", "signal", "signal_version"))
    if scored and r.get("signal_version") != forest.SIGNAL_VERSION:
        raise ValueError("unrecognized routing score in observation")
    accepted = "accepted" in (r["status"], r.get("raw_status"))
    if "fit_rows" in r and (
        type(r["fit_rows"]) is not int or r["fit_rows"] != min(4096, demand.context_size(r["rows"]))
    ):
        raise ValueError("invalid fit support in observation")
    reason = str(r.get("reason"))
    failed_score = reason.startswith("routing error ") or reason == "nonfinite routing score"
    if not (accepted or scored or failed_score or "cutoff" in r or "fit_rows" in r):
        return
    expected = scored or failed_score or r["group"] == "nine-wide" or "cutoff" in r
    if r["group"] == "history" and r.get("classes"):
        from mixture367.pilot_response import GRAPH

        expected |= routing.history_family(r["address"])[0] == GRAPH
    if expected:
        fit = min(4096, demand.context_size(r["rows"]))
        engines = ("sklearn-classifier",) if r["classes"] else ("dense", "sklearn-tied")
        failed = not accepted and "fit_rows" not in r and failed_score and "signal" not in r
        if (
            r.get("signal_version") != forest.SIGNAL_VERSION
            or r.get("routing_rows") != min(2048, 2 * fit // 3)
            or r.get("routing_engine") not in engines
            or not failed
            and (type(r.get("signal")) not in (float, int) or not math.isfinite(r["signal"]))
        ):
            raise ValueError("missing or invalid routing evidence in observation")


def check_observation(r):
    group = r["group"]
    if group == "equal":
        if "observation" in r or r.get("mask"):
            raise ValueError("observation on Equal-weight slot")
        return
    arm = r.get("mask_group")
    choice = r.get("mask")
    if (
        r.get("observation") != obs.VERSION
        or r.get("observation_s", -1) < 0
        or (arm not in ("fresh", "supplement") if group == "typed" else arm != group)
        or r.get("missing") is not (bool(choice) or r.get("prior_missing"))
        or type(r.get("prior_missing")) is not bool
        or "mask" not in r
        or (choice is not None and (not isinstance(choice, dict) or not choice))
    ):
        raise ValueError("inconsistent observation record")
    if choice and (
        r["prior_missing"]
        or arm == "native"
        or r.get("masked_cells", 0) <= 0
        or choice.get("rate") not in obs.RATES
        or choice.get("mode") not in ("random", "conditional")
        or type(choice.get("seed")) is not int
        or r.get("base_oob") != "accepted"
        or r.get("oob") != "accepted"
        or not 0 <= r.get("base_pvalue", -1) <= 1
        or not 0 <= r.get("pvalue", -1) <= 1
        or min(r.get("filter_s", -1), r.get("base_filter_s", -1)) < 0
    ):
        raise ValueError("missing observation filter result")
    if group == "typed":
        column = obs.template(r["slot"])
        if (arm == "supplement") != bool(column):
            raise ValueError("changed observation request")
        if column:
            wanted = (
                None
                if column == 1
                else dict(
                    mode="conditional" if column % 2 else "random",
                    rate=obs.RATES[column - 2],
                    seed=r["address"],
                )
            )
            if choice != wanted:
                raise ValueError("changed supplementary observation")


def mask_census(accepted, attempts):
    for r in accepted.values():
        check_observation(r)
    results = []
    for arm in ("fresh", "supplement", "native", "history", "nine-wide", "equal"):

        def belongs(r, arm=arm):
            return r.get("mask_group", r["group"]) == arm

        final = [r for r in accepted.values() if belongs(r)]
        observed = [r for r in attempts if belongs(r) and "observation" in r]
        changed = [r for r in observed if r["mask"]]
        failed = [r for r in changed if r["status"] == "refused"]
        results.append(
            dict(
                arm=arm,
                tables=len(final),
                prior_missing=None
                if arm == "equal"
                else sum(r.get("prior_missing", False) for r in final),
                random=sum((r.get("mask") or {}).get("mode") == "random" for r in final),
                conditional=sum((r.get("mask") or {}).get("mode") == "conditional" for r in final),
                missing=None if arm == "equal" else sum(r.get("missing", False) for r in final),
                categorical=sum(r.get("categories", 0) > 0 for r in final),
                columns=sum(r["width"] for r in final),
                wide=sum(r["width"] > 64 for r in final),
                masked_proposals=len(changed),
                refused_after_mask=len(failed),
                mask_work_s=sum(r["observation_s"] for r in observed),
                refused_work_s=sum(r["wall"] for r in failed),
            )
        )
    return results


def records(path):
    """Match delivered bytes and logical proposals, independently of timing or worker ID."""
    grants = []
    groups = {}
    outcomes = {}
    extra = Counter()
    for r in stream(path):
        kind = r["section"]
        if kind == "grant":
            grants.append(r)
        elif kind == "attempt":
            key = (r["gid"], r["slot"], r["attempt"])
            if key in outcomes:
                raise ValueError("duplicate attempt")
            signature = {
                k: v
                for k, v in r.items()
                if k not in ("cpu", "wall", "worker", "filter_version") and not k.endswith("_s")
            }
            outcomes[key] = hashlib.sha256(
                json.dumps(signature, sort_keys=True, allow_nan=False).encode()
            ).digest()
        elif kind == "update":
            gid = r["gid"]
            if gid in groups:
                raise ValueError("duplicate batch")
            groups[gid] = (r["input_sha256"], r["slots"], r["addresses"])
        elif kind == "extra-attempt":
            extra[r["status"]] += 1
    return grants, groups, outcomes, extra


def stream(path):
    with gzip.open(path, "rt") as source:
        yield from map(json.loads, source)


def compare(original, repeated):
    grants, groups, attempts, extra = records(original)
    given, inputs, results, unused = records(repeated)
    if grants != given or groups != inputs or not groups:
        raise ValueError("different source addresses or prepared batches")
    if list(groups) != list(inputs):
        raise ValueError("different batch delivery order")
    if attempts != results or not attempts:
        raise ValueError("different proposal outcomes")
    return dict(
        batches=len(inputs),
        tables=sum(len(r[1]) for r in groups.values()),
        grants=len(grants),
        proposals=len(attempts),
        extra_before=extra.total(),
        extra_after=unused.total(),
        matching_inputs=True,
        matching_outcomes=True,
        group_sha256=hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest(),
    )


def supply(series, path, *, original=None, spares=0):
    source = series.cases[0]
    tape = None if original is None else series.replay(stream(original))
    with gzip.open(path, "xt", compresslevel=1) as log:

        def emit(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=log)

        start = time.monotonic()
        touched = Counter()
        with (
            pool.backing(source, series=series) as backing,
            pool.Pages(source, backing.fileno(), series=series) as pages,
            pool.Farm(
                source,
                backing.fileno(),
                emit,
                series=series,
                replay=() if tape is None else tape.grants,
                strict_replay=original is not None,
                spares=spares,
            ) as farm,
        ):
            last = pending = start
            total = 0
            for pos in range(len(series.groups)):
                while True:
                    gid = series.pick(pos, farm.ready) if tape is None else tape.order[pos]
                    if gid is not None and gid in farm.ready:
                        break
                    farm.poll(start + 28800)
                    now = time.monotonic()
                    if now - max(last, pending) >= 30:
                        print(
                            f"stage=cpu_supply pending group={pos + 1}/{len(series.groups)} "
                            f"delivered={total} accepted={farm.outcomes['accepted']} "
                            f"refused={farm.outcomes['refused']} seconds={now - start:.1f}",
                            flush=True,
                        )
                        log.flush()
                        pending = now
                g = series.groups[gid]
                raw = pages.read(g, farm.take(gid=gid))
                raw.check(len(g.slots), g.rows, g.width)
                index = series.index(gid)
                total += len(g.slots)
                touched[index] += len(g.slots)
                emit(
                    dict(
                        section="update",
                        gid=gid,
                        slots=g.slots,
                        addresses=[r["address"] for r in raw.records],
                        input_sha256=input_replay.digest(
                            raw, expected=tape.expected(gid) if tape is not None else None
                        ),
                        elapsed=time.monotonic() - start,
                    )
                )
                farm.release(gid)
                now = time.monotonic()
                if now - last >= 30 or pos + 1 == series.ends[index] or pos == 0:
                    pids = [os.getpid(), *(p.pid for _, p in farm.workers.values())]
                    host = host_memory.snapshot(
                        pos + 1, pids, os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                    )
                    emit(
                        dict(
                            section="snapshot",
                            groups=pos + 1,
                            tables=total,
                            pss=host["pss"],
                            in_flight=farm.peak_in_flight,
                            ready=farm.peak_ready_tables,
                        )
                    )
                    print(
                        f"stage=cpu_supply group={pos + 1}/{len(series.groups)} tables={total} "
                        f"refused={farm.outcomes['refused']} seconds={now - start:.1f} "
                        f"tables_s={total / (now - start):.3f} pss_bytes={host['pss']}",
                        flush=True,
                    )
                    log.flush()
                    last = now
            farm.complete()
        if any(touched[i] != c.count for i, c in enumerate(series.cases)):
            raise ValueError("missing deliveries")
        return farm.assistance()


def audit(series, path, out):
    summaries = []
    masks = []
    previous = 0.0
    base = 0
    for index, (case, end) in enumerate(zip(series.cases, series.ends, strict=True)):
        attempts = []
        extras = []
        receipt = []
        peaks = []
        cursor = 0
        with gzip.open(path, "rt") as stream:
            for r in map(json.loads, stream):
                if r["section"] == "snapshot":
                    if base < r["groups"] <= end:
                        peaks.append(r)
                    continue
                if r["section"] == "grant":
                    if grant_index(r, len(series.cases)) == index:
                        r.pop("segment", None)
                        receipt.append(r)
                    continue
                if r["section"] == "update":
                    if series.index(cursor) != series.index(r["gid"]):
                        raise ValueError("update crossed a window boundary")
                    cursor += 1
                if series.index(r["gid"]) != index:
                    continue
                r["gid"] -= base
                if r["section"] == "attempt":
                    attempts.append(r)
                elif r["section"] == "extra-attempt":
                    extras.append(r)
                elif r["section"] == "update":
                    receipt.append(r)
                else:
                    raise ValueError("unexpected supply event")
        for attempt in attempts + extras:
            if isinstance(case, pool.Screened):
                variable.screen_outcome(attempt)
            if isinstance(case, (pool.Screened, pool.Tall)):
                check_routing(attempt)
        tape = input_replay.Schedule(case, receipt)
        overflow = campaign.verify(case, tape.grants, attempts + extras)
        accepted, results = variable.inventory(
            case, series.groups[base:end], attempts, overflow=overflow
        )
        costs = variable.extras(
            case, accepted, extras, Counter(r["status"] for r in extras), overflow=overflow
        )
        if case.recipe == obs.RECIPE:
            masks.extend(dict(index=index, **r) for r in mask_census(accepted, attempts))
        digests = hashlib.sha256()
        for row in receipt:
            if row["section"] != "update":
                continue
            if row["addresses"] != [accepted[slot]["address"] for slot in row["slots"]]:
                raise ValueError("different source reached the consumer")
            digests.update(bytes.fromhex(tape.expected(row["gid"])))
        seconds = receipt[-1]["elapsed"] - previous
        if seconds <= 0 or not peaks or peaks[-1]["groups"] != end:
            raise ValueError("incomplete supply clock")
        previous += seconds
        summaries.append(
            dict(
                index=index,
                seed=case.seed,
                offset=case.offset,
                workers=case.workers,
                pages=case.pages,
                groups=len(tape.order),
                tables=case.count,
                refused=len(attempts) - case.count,
                grants=len(tape.grants),
                **results,
                **costs,
                seconds=seconds,
                tables_s=case.count / seconds,
                worker_s=sum(r["wall"] for r in attempts + extras),
                high_water_in_flight=peaks[-1]["in_flight"],
                high_water_ready=peaks[-1]["ready"],
                sampled_pss_peak_gib=max(
                    (r["pss"] / 2**30 for r in peaks if r["pss"]), default=None
                ),
                delivered_sha256=digests.hexdigest(),
            )
        )
        base = end
    if masks:
        report._write(out, "observation-census", masks)
    report._write(out, "cpu-supply", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--windows", type=Path)
    mode.add_argument("--cycle", choices=("C128", obs.RECIPE))
    p.add_argument("--window-recipe", choices=("C128", obs.RECIPE))
    p.add_argument("--screen", action="store_true")
    p.add_argument("--measured", action="store_true")
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=Path, help="Prior complete supply.jsonl.gz from the same case")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--pages", type=int, required=True)
    args = p.parse_args()
    if args.cycle:
        if args.window_recipe or args.screen or args.measured:
            p.error("--window-recipe, --screen and --measured require --windows")
        chosen = cycle(args.cycle, args.workers, args.pages)
    else:
        with args.windows.open() as stream:
            chosen = validate(
                [json.loads(next(stream)) for _ in range(3)],
                args.workers,
                args.pages,
                recipe=args.window_recipe or "C128",
                screened=args.screen,
                measured=args.measured,
            )
    graph.install(args.upstream)
    args.out.mkdir(parents=True, exist_ok=False)
    file = args.out / "supply.jsonl.gz"
    if args.repeat:
        ref = args.out / "reference"
        ref.mkdir()
        audit(reference_series(chosen, args.repeat), args.repeat, ref)
    supply(chosen, file, original=args.repeat)
    audit(chosen, file, args.out)
    if args.repeat:
        report._write(args.out, "cpu-match", [compare(args.repeat, file)])
