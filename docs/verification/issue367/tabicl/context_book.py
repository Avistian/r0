"""Build the course follow-up from checked anonymous records. Only NumPy is needed."""

import argparse
import json
import math
from pathlib import Path

from context_cutoffs import analyze as cutoffs
from context_ranking import analyze as ranking
from context_results import DIAG_SHA, ERRORS_SHA, analyze
from view_comparisons import DOC, FIRST, LETTERS, SECOND, TASKS, read, scores, summarize

ROOT = DOC / "context-catalog"
SOURCE = DOC / "course"
TRIALS = ("fixed", "varied")
HISTORY_SHA = "ffcd1967d329aee48099ea1b5c7aafd10041a085a4edc6b28c00681b71bbf76c"
TIME_SHA = "4c6c7b45b37c580cbd149344f973aa5b4bb3ec7f74d0e3393b1016fd393940d0"
VIEWS_SHA = "f55ad6d8b565150ad16c802b4d71f0381c8767c298b5df667fafe4cf160ca104"
COSTS_SHA = "daf4f13416e4a4d2120203fef8df4cec318a2d6dac12a3c44f3474c30669fd36"
CALIBRATION_SHA = "50612635fbcee5683a16578f187ca52993f320600e468781a4820677e813d5c0"


def scores_by_dataset():
    primary = read(DOC / "outcomes/errors.csv", FIRST)
    repeat = read(ROOT / "repeat-errors.csv", SECOND)
    results = read(ROOT / "context-errors.csv", ERRORS_SHA)
    samples = []
    for i, (p, r, o) in enumerate(zip(primary, repeat, results, strict=True), 1):
        if not (
            p["number"] == r["number"] == o["number"] == str(i)
            and p["task"] == r["task"] == o["task"]
        ):
            raise ValueError("unmatched dataset")
        item = dict(
            task=p["task"],
            constant=float(p["constant"]),
            released=float(p["released"]),
            queries=int(o["queries"]),
            context=int(o["context"]),
        )
        for letter in LETTERS:
            item["original_" + letter] = float(r["repeat_" + letter])
            for mode in TRIALS:
                name = mode + "_" + letter
                item[name] = float(o[name])
        samples.append(item)
    return samples


def extra_views():
    reports = {}
    for name, pin, modes in (
        ("view-errors.csv", VIEWS_SHA, ("ranks", "levels", "bins")),
        ("calibration-errors.csv", CALIBRATION_SHA, ("temperature", "monotone")),
    ):
        tasks, values = scores(ROOT / name, pin, modes)
        for key, matrix in values.items():
            value = float(summarize(tasks, matrix).mean())
            if reports.setdefault(key, value) != value:
                raise ValueError("starting score changed")
    work = read(ROOT / "view-work.csv", COSTS_SHA)
    widths = {}
    for mode in ("original", "ranks", "levels", "bins"):
        rows = [r for r in work if r["view"] == mode]
        if len(rows) != 48:
            raise ValueError("missing width record")
        widths[mode] = max(int(r["width"]) for r in rows)
    return reports, widths


def training(history, timing):
    times = []
    curves = {mode: {} for mode in TRIALS}
    incomplete = False
    names = set()
    for mode in TRIALS:
        for i, letter in enumerate(LETTERS):
            key = "v2-context-" + mode + "-" + letter
            names.add(key)
            rows = [r for r in history if r["condition"] == key]
            if [int(r["step"]) for r in rows] != list(range(0, 2501, 250)):
                raise ValueError("missing synthetic validation measurement")
            if int(rows[-1]["support"]) != (7680000 if mode == "fixed" else 15360000):
                raise ValueError("different labeled exposure")
            for r in rows:
                if not math.isclose(sum(float(r[t]) for t in TASKS) / 3, float(r["macro"])):
                    raise ValueError("unexpected synthetic average")
            curves[mode][letter] = [{k: float(r[k]) for k in ("macro", *TASKS)} for r in rows]
            calls = [r for r in timing if r["condition"] == key]
            if (
                not calls
                or int(calls[0]["start"]) != 0
                or int(calls[-1]["step"]) != 2500
                or calls[-1]["timing"] != "measurement"
                or any(u["step"] != v["start"] for u, v in zip(calls, calls[1:], strict=False))
            ):
                raise ValueError("incomplete or inconsistent attempt chain")
            incomplete |= any(r["timing"] not in ("measurement", "pause") for r in calls)
            times.append(
                dict(
                    mode=mode,
                    seed=36701 + i,
                    n=len(calls),
                    staging=sum(float(r["staging_seconds"] or 0.0) for r in calls),
                    seconds=sum(float(r["seconds"] or 0.0) for r in calls),
                    peak=max(float(r["peak_gib"] or 0.0) for r in calls),
                )
            )
    if any(set(r["condition"] for r in records) != names for records in (history, timing)):
        raise ValueError("unexpected series")
    return dict(times=times, history=curves, incomplete=incomplete)


def content():
    results = analyze(ROOT, ERRORS_SHA, DIAG_SHA)
    side, width = extra_views()
    stats = training(
        read(ROOT / "context-history.csv", HISTORY_SHA), read(ROOT / "context-timing.csv", TIME_SHA)
    )
    rank = ranking()
    decision = cutoffs()
    for name in rank:
        if not math.isclose(
            rank[name]["metrics"]["recall"], results["models"][name]["quality"]["minority_recall"]
        ):
            raise ValueError("the ranking and context diagnostics disagree")
    return dict(
        results=results,
        side=side,
        width=width,
        datasets=scores_by_dataset(),
        rank=rank,
        cutoffs=decision,
        **stats,
    )


def render(values, source):
    page = (source / "context.html.in").read_text()
    raw = json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    for marker, text in (
        ("STYLE", (source / "context.css").read_text()),
        ("RUNTIME", (source / "context.js").read_text()),
        ("DATA", raw),
    ):
        placeholder = "@" + marker + "@"
        if page.count(placeholder) != 1:
            raise ValueError("different page template")
        page = page.replace(placeholder, text)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parsed = parser.parse_args()
    html = render(content(), SOURCE)
    with parsed.out.open("x", encoding="utf-8") as f:
        f.write(html)
