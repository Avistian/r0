"""Reconcile Modal evidence against the archived inputs before comparing architectures."""

import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path

from graph_supply import fixed_probe

from . import budget, compute, continuation, frozen, monitors, screen, stability, train

LOSS_PERIOD = 500


def read(path):
    return json.loads(path.read_text())


def capacity(events, profile):
    cells = {}
    for e in events:
        if e["stage"] not in ("capacity", "oom"):
            continue
        key = (e["arm"], e["rows"], e["classification"])
        if key in cells:
            raise ValueError("duplicate capacity matrix entry")
        if e["stage"] == "oom":
            cells[key] = None
            continue
        n = e["rows"]
        flops = compute.forward(profile, e["arm"], n, 512, 3 * n // 4, e["classification"])
        if (
            e["features"] != 512
            or e["context"] != 3 * n // 4
            or e["forward_flops"] != flops
            or not math.isclose(compute.rate(flops, e["training_s"]), e["mfu"])
            or not all(
                0 < e[k] < math.inf for k in ("peak_gib", "inference_peak_gib", "inference_s")
            )
        ):
            raise ValueError("invalid MFU or allocation evidence")
        cells[key] = max(e["peak_gib"], e["inference_peak_gib"])
    arms = train.arms(profile)
    if set(cells) != {(a, n, t) for a in arms for n in screen.HEIGHTS for t in (True, False)}:
        raise ValueError("incomplete capacity matrix")
    results = {}
    for arm in arms:
        values = [cells[arm, n, t] for n in screen.HEIGHTS for t in (True, False)]
        results[arm] = None if None in values else max(values[-2:])
    return results


def check_exit(code, events):
    """Only the supervisor deadline permits using a partial segment."""
    if code not in (0, 124) or any(row["stage"] == "training_failed" for row in events):
        raise ValueError("training failure cannot supply a continuation")


def receipt(folder, *, allow_partial=False):
    reservation = read(folder / "reservation.json")
    result = read(folder / "result.json")
    events_path = folder / "events.jsonl"
    if (
        (result["exit_code"] != 0 and not allow_partial)
        or frozen.sha(events_path) != result["files"]["events.jsonl"]
        or result["app"] != read(folder / "app.json")["id"]
        or result["call"] != read(folder / "call.json")["id"]
        or reservation["resources"] != budget.resources(reservation["phase"])
        or reservation["usd"] != str(budget.maximum(reservation["phase"]))
    ):
        raise ValueError("invalid or incomplete Modal result")
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    packet = reservation["packet"]
    if packet["profile"] == "medium" and (
        packet.get("monitor") != monitors.DATA or events[1].get("monitor") != monitors.DATA
    ):
        raise ValueError("different monitor inputs")
    if packet["phase"] == "train":
        if packet.get("extend"):
            check_exit(result["exit_code"], events)
            saved = sum(e["stage"] == "checkpoint" for e in events)
            for i, name in enumerate(("previous.pt", "older.pt"), 1):
                path = folder / name
                if (saved > i or name in result["files"]) and (
                    not path.is_file() or frozen.sha(path) != result["files"].get(name)
                ):
                    raise ValueError("missing or different recovery state")
        state = folder / "state.pt"
        if not state.is_file() or frozen.sha(state) != result["files"].get(state.name):
            raise ValueError("missing or different saved state")
        if "midpoint.pt" in result["files"]:
            mid = folder / "midpoint.pt"
            if not mid.is_file() or frozen.sha(mid) != result["files"][mid.name]:
                raise ValueError("missing or different midpoint state")
        if packet.get("recipe", {}).get("method") and not packet["start"]:
            start = folder / "start.pt"
            if not start.is_file() or frozen.sha(start) != result["files"].get(start.name):
                raise ValueError("different initial state")
    if result["exit_code"]:
        # A returned partial segment contributes only its last durably checkpointed prefix.
        if packet["phase"] != "train" or "state.pt" not in result["files"]:
            raise ValueError("incomplete interrupted result")
        last = [i for i, e in enumerate(events) if e["stage"] == "checkpoint"]
        if not last or result["step"] != events[last[-1]]["step"]:
            raise ValueError("missing resume checkpoint")
        events = events[: last[-1] + 1]
    if (
        events[0]["stage"] != "setup"
        or (not result["exit_code"] and events[-1]["stage"] != "complete")
        or "A100" not in events[0]["gpu"]
        or events[0]["source"] != packet["source"]
        or events[0]["revision"] != packet["revision"]
        or events[0]["profile"] != packet["profile"]
        or events[1]["stage"] != "verified"
        or events[1]["digest"] != packet["data"]
        or packet["phase"] != reservation["phase"]
    ):
        raise ValueError("wrong hardware, source or input digest")
    for e in events:
        if e["stage"] == "dispatch":
            method = e.get("method", "original")
            expected = packet.get("recipe", packet).get("method", "original")
            if packet.get("purpose") != "stability" and expected != method:
                raise ValueError("different dispatch method")
            screen.verify_operators(method, e["operators"])
    return reservation, result, events


def pilot(folder):
    reservation, result, events = receipt(folder)
    packet = reservation["packet"]
    outcomes = [e for e in events if e["stage"] == "stability"]
    starts = [e["recipe"] for e in events if e["stage"] == "pilot"]
    if (
        packet.get("purpose") != "stability"
        or packet["phase"] != "survey"
        or packet["profile"] != "small"
        or packet["cache"] != frozen.MANIFEST
        or [e["method"] for e in events if e["stage"] == "dispatch"] != list(stability.METHODS)
        or starts
        != [
            train.Recipe("tabicl", 36701, "small", train.RETRY_STEPS, m).record()
            for m in stability.METHODS
        ]
        or any(e["arm"] != "tabicl" or e["seed"] != 36701 for e in outcomes)
    ):
        raise ValueError("unmatched stability pilot")
    return dict(
        profile=packet["profile"],
        tree=packet["tree"],
        data=packet["data"],
        app=result["app"],
        outcomes=outcomes,
        selected=stability.select(outcomes),
    )


def repair_horizon(seconds, remaining):
    if set(seconds) != set(train.ARMS) or not all(0 < x < math.inf for x in seconds.values()):
        raise ValueError("invalid repair survey")
    units = sum(
        math.ceil(train.RETRY_STEPS * s / (budget.TIMEOUTS["train"] - 350))
        for s in seconds.values()
    )
    return (
        train.RETRY_STEPS
        if (len(frozen.SCHEDULES) * units + 1) * budget.maximum("train") <= remaining
        else 0
    )


def survey(folder):
    reservation, result, events = receipt(folder)
    packet = reservation["packet"]
    profile = packet["profile"]
    arms = train.arms(profile)
    extend = packet.get("extend", False)
    if (
        packet["phase"] != "survey"
        or packet["cache"] != (continuation.MANIFEST if extend else frozen.MANIFEST)
        or (extend and (profile != "medium" or packet["data"] != continuation.DATA))
        or Counter(e["arm"] for e in events if e["stage"] == "dispatch") != dict.fromkeys(arms, 2)
    ):
        raise ValueError("incomplete survey")
    peaks = capacity(events, profile)
    timings = [e for e in events if e["stage"] == "timing"]
    if [v["arm"] for v in timings] != list(arms):
        raise ValueError("unmatched survey timings")
    seconds = {v["arm"]: v["seconds_per_update"] for v in timings}
    extra = {}
    if extend:
        from . import boundaries

        extra["boundaries_sha256"] = boundaries.validate(
            [e for e in events if e["stage"] == "boundary"]
        )
        probes = [e for e in events if e["stage"] == "probe_survey"]
        if [v["arm"] for v in probes] != list(arms) or any(
            fixed_probe.verify(v) != v["scores"] for v in probes
        ):
            raise ValueError("unmatched fixed probe survey")
        extra["probe_seconds"] = {v["arm"]: v["seconds"] for v in probes}
    remaining = budget.LIMIT - Decimal(reservation["screen_usd"])
    method = packet.get("method", "original")
    if profile == "medium":
        if method != "muon" or packet.get("pilot"):
            raise ValueError("unqualified medium survey")
        steps = screen.medium_horizon(
            seconds, remaining, extend=extend, probes=extra.get("probe_seconds")
        )
    else:
        if method not in train.METHODS or bool(packet.get("pilot")) != (method != "original"):
            raise ValueError("unqualified repair survey")
        steps = (
            screen.horizon(seconds, remaining)
            if method == "original"
            else repair_horizon(seconds, remaining)
        )
    if profile == "paper" and steps < 5000:
        steps = 0
    return dict(
        profile=profile,
        method=method,
        pilot=packet.get("pilot"),
        **({"extend": True} if extend else {}),
        **({"monitor": packet["monitor"]} if profile == "medium" else {}),
        steps=steps,
        remaining_usd=str(remaining),
        peaks=peaks,
        revision=packet["revision"],
        tree=packet["tree"],
        data=packet["data"],
        seconds=seconds,
        timing=timings,
        **extra,
        capacity=[e for e in events if e["stage"] in ("capacity", "oom")],
        dispatch=[e for e in events if e["stage"] == "dispatch"],
        parameters={e["arm"]: e["parameters"] for e in events if e["stage"] == "capacity_start"},
        gpu=events[0]["gpu"],
        torch=events[0]["torch"],
        app=result["app"],
    )


def qualify(survey_result, recipe, tree, data):
    if (
        survey_result["tree"] != tree
        or survey_result["data"] != data
        or survey_result["profile"] != recipe.profile
        or survey_result["steps"] != recipe.steps
        or survey_result.get("extend", False) != recipe.extend
        or survey_result.get("method", "original") != recipe.method
        or (recipe.profile == "medium" and survey_result.get("monitor") != monitors.DATA)
        or (recipe.profile == "paper" and recipe.steps < 5000)
    ):
        raise ValueError("recipe does not match the hardware survey")


def interval(recipe, entries, event, start):
    position = event["step"]
    if position <= start or event["updates"] != position - start or position > recipe.steps:
        raise ValueError("missing or repeated updates")
    flops = sum(
        compute.forward(
            recipe.profile, recipe.arm, frozen.CONTEXT + frozen.QUERIES, f, frozen.CONTEXT, bool(k)
        )
        for _, f, k in entries[start * frozen.BATCH : position * frozen.BATCH]
    )
    if (
        flops != event["forward_flops"]
        or not math.isclose(event["mfu"], compute.rate(flops, event["seconds"]))
        or not math.isclose(event["tables_s"], (position - start) * frozen.BATCH / event["seconds"])
    ):
        raise ValueError("training counters disagree with frozen stream")
    return position


def learning(entries, events, period=LOSS_PERIOD):
    """Reduce logged interval means with the number of active updates per specialist."""
    cursor, rows = 0, []
    counts, totals = Counter(), Counter()
    losses = {"classification": "cross_entropy", "regression": "pinball"}
    for event in events:
        end = event["step"]
        if (
            end <= cursor
            or end - cursor != event["updates"]
            or end > (len(rows) + 1) * period
            or end * frozen.BATCH > len(entries)
        ):
            raise ValueError("unmatched loss interval")
        active = Counter()
        for i in range(cursor * frozen.BATCH, end * frozen.BATCH, frozen.BATCH):
            for kind in {bool(k) for _, _, k in entries[i : i + frozen.BATCH]}:
                active["classification" if kind else "regression"] += 1
        counts.update(active)
        for task, key in losses.items():
            if bool(active[task]) != (key in event) or not 0 <= event.get(key, 0) < math.inf:
                raise ValueError("inconsistent specialist loss")
            totals[key] += active[task] * event.get(key, 0)
        cursor = end
        if end % period == 0:
            row = dict(end=end)
            for task, key in losses.items():
                row[task] = counts[task]
                row[key] = totals[key] / counts[task] if counts[task] else None
            rows.append(row)
            counts.clear()
            totals.clear()
    if not rows or cursor % period:
        raise ValueError("incomplete loss curve")
    return rows


def monitor_history(recipe, rows):
    """Keep interim checks across restarts without selecting on early scores."""
    if (
        [e["step"] for e in rows] != [1500, recipe.steps // 2]
        or any(
            e["stage"] != "monitor"
            or e.get("monitor") != monitors.DATA
            or e["arm"] != recipe.arm
            or e["seed"] != recipe.seed
            or e["method"] != recipe.method
            or e["passed"] != stability.passes(e["metrics"], profile=recipe.profile)
            for e in rows
        )
        or rows[-1]["metrics"]["regression"]["spread"] < 0.001
    ):
        raise ValueError("unmatched or collapsed medium monitor")


def probe_history(recipe, rows):
    train.validate_probes(recipe, rows, recipe.steps)


def cell(folders, recipe, meta, qualification):
    """Trace each activated specialist through the exact sequence of updates and resumes."""
    entries = frozen.ordered(meta, recipe.seed)
    previous, cursor, total_flops, clock, worker = None, 0, 0, 0.0, 0.0
    fingerprints = {}
    probes = []
    checkpoints = {}
    calls, training, devices = [], [], []
    interim = []
    for index, folder in enumerate(folders):
        res, result, events = receipt(folder, allow_partial=index < len(folders) - 1)
        packet = res["packet"]
        qualify(qualification, recipe, packet["tree"], packet["data"])
        opened = events[2]
        if (
            packet["survey"] != qualification["app"]
            or packet["data"] != meta["data"]
            or packet.get("extend", False) != recipe.extend
            or packet["recipe"] != recipe.record()
            or packet["start"] != cursor
            or packet["resume"] != previous
            or opened["stage"] != "open"
            or opened["arm"] != recipe.arm
            or opened["seed"] != recipe.seed
            or opened["step"] != cursor
            or (cursor and opened["fingerprint"] != fingerprints[cursor])
            or (
                not cursor
                and recipe.extend
                and opened["fingerprint"] != continuation.PARENTS[recipe.arm, recipe.seed][1]
            )
            or [e["arm"] for e in events if e["stage"] == "dispatch"] != [recipe.arm]
        ):
            raise ValueError("unmatched training continuation")
        fingerprints[cursor] = opened["fingerprint"]
        for e in events:
            if e["stage"] == "training":
                cursor = interval(recipe, entries, e, cursor)
                clock += e["seconds"]
                total_flops += e["forward_flops"]
                training.append(e)
            elif e["stage"] == "probe":
                if cursor != e["step"]:
                    raise ValueError("wrong fixed probe step")
                probes.append(e)
            elif e["stage"] == "monitor":
                if e["step"] != cursor:
                    raise ValueError("wrong monitor step")
                interim.append(e)
            elif e["stage"] == "checkpoint":
                if e["step"] != cursor:
                    raise ValueError("wrong checkpoint step")
                fingerprints[cursor] = e["fingerprint"]
                checkpoints[cursor] = folder
        if result["step"] != cursor or cursor not in checkpoints or cursor <= opened["step"]:
            raise ValueError("missing last checkpoint")
        previous = result["files"]["state.pt"]
        worker += result["seconds"]
        calls.append(result["app"])
        devices.append(events[0]["gpu"])
    if cursor != recipe.steps or cursor // 2 not in checkpoints:
        raise ValueError("incomplete run")
    if recipe.profile == "medium":
        monitor_history(recipe, interim)
    if recipe.extend:
        probe_history(recipe, probes)
    confirmation = None
    if recipe.method != "original":
        rows = [e for e in events if e["stage"] == "confirmation"]
        if (
            len(rows) != 1
            or rows[0]["method"] != recipe.method
            or rows[0]["step"] != cursor
            or rows[0]["arm"] != recipe.arm
            or rows[0]["seed"] != recipe.seed
            or rows[0]["passed"] != stability.passes(rows[0]["metrics"], profile=recipe.profile)
            or (recipe.profile == "medium" and rows[0].get("monitor") != monitors.DATA)
        ):
            raise ValueError("missing or invalid stability check")
        confirmation = rows[0]
    curve = learning(entries, training)
    counts = {task: sum(row[task] for row in curve) for task in train.tasks.TASKS}
    if counts != [e["counts"] for e in events if e["stage"] == "checkpoint"][-1]:
        raise ValueError("different trained specialist counts")
    return dict(
        fingerprints=fingerprints,
        checkpoints=checkpoints,
        confirmation=confirmation,
        interim=interim,
        probes=probes,
        calls=calls,
        devices=devices,
        counts=counts,
        curve=curve,
        updates=cursor,
        worker_seconds=worker,
        seconds=clock,
        steps_per_s=cursor / clock,
        tables_s=frozen.BATCH * cursor / clock,
        peak_gib=max(e["peak_gib"] for e in training),
        mfu=compute.rate(total_flops, clock),
        forward_flops=total_flops,
        log=training,
    )


if __name__ == "__main__":
    import sys

    report = survey(Path(sys.argv[1]))
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("capacity", "timing", "dispatch")})
    )
