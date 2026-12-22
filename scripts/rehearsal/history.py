"""Link curve points to paired training progress, then reconstruct the scheduled checks."""

import json
import math
from pathlib import Path

from graph_supply import checkpoint_store, deferred, fixed_probe, on_track, review_rules

from . import curve, dynamics, plan


def chronology(points):
    schedule = curve.points()
    offset = 0
    result = []
    for i, p in enumerate(points):
        key = (p["stage"], p["stage_tables"], p["tables"])
        if i >= len(schedule) or key != schedule[i]:
            raise ValueError("missing or reordered window")
        if i and p["stage"] != result[-1]["stage"]:
            offset = result[-1]["updates"]
        step = p["stage_updates"]
        if (
            type(step) is not int
            or (not i and step != 0)
            or (i and step + offset <= result[-1]["updates"])
        ):
            raise ValueError("reversed optimizer clock")
        result.append(dict(p, updates=offset + step))
    return result


def tails(rows):
    regression = 0
    measured = 0
    maximum = None
    over_10 = 0
    over_1k = 0
    for r in rows:
        if not r["classification"]:
            regression += r["count"]
        q = r.get("query_stats", {})
        if not q:
            continue
        if (
            r["classification"]
            or not 0 <= q["over_1k"] <= q["over_10"] <= r["count"]
            or not 0 < q["scale"] < math.inf
            or not 0 <= 2 * q["zero_pinball"] <= q["max_abs_z"] + 1e-8 < math.inf
            or bool(q["over_1k"]) != (q["max_abs_z"] > 1000)
            or bool(q["over_10"]) != (q["max_abs_z"] > 10)
        ):
            raise ValueError("invalid regression tail measurement")
        measured += r["count"]
        over_10 += q["over_10"]
        over_1k += q["over_1k"]
        if maximum is None or q["max_abs_z"] > maximum["query_stats"]["max_abs_z"]:
            maximum = r
    q = maximum["query_stats"] if maximum else {}
    return dict(
        regression=regression,
        measured=measured,
        over_10=over_10,
        over_1k=over_1k,
        max_abs_z=q.get("max_abs_z"),
        zero_at_max=q.get("zero_pinball"),
        scale_at_max=q.get("scale"),
        loss_at_max=maximum["loss"] if maximum else None,
        max_at_cursor=maximum["cursor"] if maximum else None,
    )


def stage_events(folder):
    """Only unbranched, fully reconciled histories can be published here."""
    with (folder / "events.jsonl").open() as f:
        for line in f:
            entry = json.loads(line)
            if entry["stage"] != folder.name or entry["section"] == "halt":
                raise ValueError("wrong or halted event stream")
            if entry["section"] == "restored" and (entry["previous"] or entry["older"]):
                raise ValueError("recovery requires separate review")
            yield entry


def validation(folder, state):
    marker = state["journal"]["validation"]
    if marker["stage"] != folder.name:
        raise ValueError("different stage for validation")
    if marker["version"] == deferred.VERSION:
        digest = checkpoint_store.latest(folder)[1]["sha256"]
        return deferred.approved(state, digest, deferred.read(folder, digest), final=False)
    on_track.verify(marker, folder.name, state["step"], states=deferred.weights(state))
    return marker


def review_row(stage, tables, step, item):
    label = item["scope"]
    record = item["scores"]
    value = review_rules.validate(record, label)
    return dict(
        stage=stage,
        scope=label,
        tables=tables,
        stage_updates=step,
        context_cap=record["context_cap"],
        loss=value,
        at_cap=record["full_length_relative_loss"],
        under_cap=record.get("short_length_relative_loss"),
        seconds=record["seconds"],
        worker_seconds=item["seconds"],
        **{k: v["relative_loss"] for k, v in record["by_task"].items()},
    )


def offline_rows(folder, state, start):
    """Match CPU scores to the cursor that produced each frozen pair."""
    digest = checkpoint_store.latest(folder)[1]["sha256"]
    receipt = deferred.read(folder, digest)
    deferred.approved(state, digest, receipt, final=False)
    marker = state["journal"]["validation"]
    cursors = {}
    for event in stage_events(folder):
        if event["section"] != "review_pending":
            continue
        key = (event["step"], event["sha256"], event["weights"])
        cursor = cursors.setdefault(key, event["cursor"])
        if cursor != event["cursor"] or event["step"] != event["class_step"] + event["reg_step"]:
            raise ValueError("unmatched deferred review clock")
    rows = []
    for (request, scope), result in zip(deferred.scopes(marker), receipt["results"], strict=True):
        step = request["step"]
        cursor = cursors[step, request["sha256"], request["weights"]]
        item = dict(scope=scope, scores=result["scores"], seconds=0.0)
        rows.append(review_row(folder.name, start + cursor, step, item))
    return rows


def outline(root, stage, points):
    """Rebuild the joined model, stage, specialist, development and synthetic clocks."""
    folder = root / stage
    state = checkpoint_store._load(folder, previous=False)
    marker = validation(folder, state)
    states = deferred.weights(state)
    start = sum(plan.COUNTS[: "ABC".index(stage)])
    updates = []
    checks = []
    sizes = []
    saved = {}
    synth = []
    scope = []
    cursor = cstep = rstep = 0
    for item in stage_events(folder):
        kind = item["section"]
        if kind == "update":
            cursor += item["count"]
            if item["stepped"]:
                cstep += int(item["classification"])
                rstep += int(not item["classification"])
            updates.append(item)
        if (item["cursor"], item["class_step"], item["reg_step"]) != (cursor, cstep, rstep):
            raise ValueError("wrong stage or optimizer clock")
        if kind == "saved":
            if cursor in saved:
                raise ValueError("duplicate saved cursor")
            saved[cursor] = (cstep + rstep, item["sha256"])
        elif kind == "synthetic":
            metric = fixed_probe.verify(item)
            if metric != item["scores"] or item["alerts"]:
                raise ValueError("failed synthetic check")
            synth.append(dict(step=cstep + rstep, panel=item["panel"], scores=metric))
            sizes.extend(
                dict(stage=stage, tables=start + cursor, stage_updates=cstep + rstep, **bucket)
                for bucket in item["buckets"]
            )
            checks.append(
                dict(
                    stage=stage,
                    tables=start + cursor,
                    stage_updates=cstep + rstep,
                    seconds=item["seconds"],
                    **metric,
                )
            )
        elif kind == "development":
            scope.append(review_row(stage, start + cursor, cstep + rstep, item))
    if state["journal"]["validation"]["version"] == deferred.VERSION:
        if scope:
            raise ValueError("mixed synchronous and deferred reviews")
        scope = offline_rows(folder, state, start)
    if cursor != state["cursor"] or cstep + rstep != state["step"] or marker["synthetic"] != synth:
        raise ValueError("inconsistent validation clocks")
    actual_points = [p for p in points if p["stage"] == stage and p["stage_tables"]]
    for p in actual_points:
        c = p["stage_tables"]
        source = json.loads((curve.location(root, stage, c) / "source.json").read_bytes())
        if saved[c] != (p["stage_updates"], source["sha256"]):
            raise ValueError("missing saved source")
    if (
        len(actual_points) + 1 != len(saved)
        or not actual_points
        or actual_points[-1]["stage_tables"] != cursor
    ):
        raise ValueError("incomplete curve receipt")
    first = next(p for p in points if p["tables"] == start)
    last = actual_points[-1]
    if first["weights_sha256"] != marker["history"][0]["weights"] or last[
        "weights_sha256"
    ] != on_track.fingerprint(states):
        raise ValueError("unexpected weight change between stages")
    expected = [(r["step"], "fast", r["fast"]["loss"]) for r in marker["history"]]
    expected.insert(1, (0, stage, marker["history"][0]["entry"]["loss"]))
    if marker.get("final"):
        expected.append((state["step"], stage, marker["final"]["result"]["loss"]))
    if [(r["stage_updates"], r["scope"], r["loss"]) for r in scope] != expected:
        raise ValueError("different reviewed points")
    return dict(
        stage=stage,
        checks=checks,
        synthetic_sizes=sizes,
        reviews=scope,
        tails=tails(updates),
        training=dynamics.measure(
            stage, state["identity"], updates, [p["stage_tables"] for p in actual_points], start
        ),
        steps=dict(classification=cstep, regression=rstep),
    )


def read(root: Path, destination: Path, *, complete: bool):
    points = chronology(curve.export(root, destination, complete=complete))
    stages = list(dict.fromkeys(r["stage"] for r in points))
    return points, [outline(root, s, points) for s in stages]
