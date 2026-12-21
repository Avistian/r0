"""Build the offline course reader from checked, aggregate experiment records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import course_architecture
import course_supply
import matched_catalog
import review_model

HERE = Path(__file__).resolve().parent
TASKS = ("binary", "multiclass", "regression")
CHAPTERS = ("start", "model", "training", "screen", "imbalance")


def read(path):
    return json.loads(path.read_bytes())


def inline(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def check(lab, weights):
    if (
        lab["split"] != "invented examples"
        or lab["condition"] != "v2-10000-a"
        or lab["fingerprint"] != weights
        or not lab["diagnostic_only"]
        or not 0 <= lab["max_alone_difference"] < 1e-5
        or len(lab["queries"]) != 3
        or len(lab["context"]) != 6
        or set(lab["results"]) != set(TASKS)
    ):
        raise ValueError("unmatched lesson example")
    for task, count in zip(TASKS, (2, 3, 0), strict=True):
        group = lab["results"][task]
        classes = group["classes"]
        complete = set()
        for row in group["observations"]:
            answers = []
            offset = int(row["alternate"])
            for view in lab["context"] + lab["queries"]:
                x, tree = view["values"]
                if count:
                    k = int(x > 0) if count == 2 else ("oak", "elm", "pine").index(tree)
                    answers.append(classes[(k + offset) % count])
                else:
                    answers.append((1 + 2 * x) * (-1 if offset else 1))
            if (
                len(classes) != count
                or len(row["predictions"]) != 3
                or row["labels"] != answers[:6]
                or row["actual"] != answers[6:]
                or (row["size"], offset) in complete
            ):
                raise ValueError("incorrect lesson example")
            complete.add((row["size"], offset))
            for v in row["predictions"]:
                if count:
                    if len(v) != count or not all(0 <= p <= 1 for p in v) or abs(sum(v) - 1) > 1e-6:
                        raise ValueError("invalid example probabilities")
                elif not math.isfinite(v):
                    raise ValueError("invalid example prediction")
        if complete != {(n, alt) for n in (6, 18, 72) for alt in (0, 1)}:
            raise ValueError("incomplete lesson examples")


def check_behavior(behavior):
    source = behavior["report"]
    control = source["10000"]["imbalanced"]
    official = source["released"]["imbalanced"]
    for row in (control, official):
        if (
            row["datasets"] != 16
            or abs((row["rare_recall"] + row["other_recall"]) / 2 - row["balanced_accuracy"]) > 1e-7
        ):
            raise ValueError("unmatched class recall")
    for metric, change in behavior["contrasts"]["10000"]["released"]["imbalanced"].items():
        if (
            abs(control[metric] - official[metric] - change["delta"]) > 1e-7
            or len(change["per_seed"]) != 2
            or abs(fmean(change["per_seed"]) - change["delta"]) > 1e-7
            or not change["interval"][0] <= change["delta"] <= change["interval"][1]
        ):
            raise ValueError("unmatched metric difference")


def base(directory):
    data = {"files": {}}
    review_model.read_panel(directory, data, 10000)
    lesson_file = directory / "lesson-v2-10000-a.json"
    lesson = read(lesson_file)
    data["files"][lesson_file.name] = hashlib.sha256(lesson_file.read_bytes()).hexdigest()
    run = read(directory / "paper-v2-10000-a-learning-10000.json")
    check(lesson, run["reservations"][-1]["fingerprint"])
    data["lesson"] = lesson
    measures = directory / "control-metrics.json"
    data["behavior"] = read(measures)
    check_behavior(data["behavior"])
    data["files"][measures.name] = hashlib.sha256(measures.read_bytes()).hexdigest()
    original = data["long"]["evaluations"][10000]
    if (
        original != data["screen"]["real"]["10000"]
        or not data["long"]["readiness"]["ready_for_pilot_screen"]
        or data["screen"]["chosen"]
    ):
        raise ValueError("unexpected control result")
    for name in ("native45", "history-nine"):
        series = read(directory / f"paper-v2-{name}-real-10000.json")
        for step in (2500, 5000, 7500, 10000):
            suffix = "" if step == 10000 else f"-step-{step}"
            values = review_model.pair(series["scores"], f"paper-v2-{name}-{{}}{suffix}")
            data.setdefault("early", {}).setdefault(name, {})[step] = values
        if data["early"][name][10000] != data["screen"]["real"][name]:
            raise ValueError("wrong endpoint")
    return data


def content(path):
    return path.read_text(encoding="utf-8").strip()


def check_outcomes(data, result):
    """Keep control results consistent between the original and expanded studies."""
    baseline = fmean(r["macro"] for r in data["screen"]["real"]["10000"])
    released = data["controls"]["released"]["macro"]
    if (
        abs(baseline - result["decision"]["scores"]["10000"]["macro"]) > 1e-8
        or abs(released - result["references"]["released"]["gain"]) > 1e-8
    ):
        raise ValueError("different panel scores for the original controls")
    for model, sections in data["behavior"]["report"].items():
        for task, metrics in sections.items():
            saved = result["diagnostics"][model][task]
            if set(saved) != set(metrics) or any(
                abs(v - saved[k]) > 1e-8 for k, v in metrics.items()
            ):
                raise ValueError("different control metrics")


def build(
    folder,
    *,
    catalog=None,
    seal=None,
    coverage=None,
    outcomes=None,
    study_digest=None,
    histories=None,
    followup=None,
    context_digest=None,
    repeat_digest=None,
):
    if sum(v is not None for v in (followup, context_digest, repeat_digest)) not in (0, 3):
        raise ValueError("provide a follow-up directory and two digests")
    if followup is not None and outcomes is None:
        raise ValueError("a follow-up needs the original comparison")
    if (outcomes is None) != (study_digest is None):
        raise ValueError("provide outcome directory with study digest")
    if outcomes is not None and catalog is None:
        raise ValueError("the outcome comparison requires the selected recipe catalog")
    if coverage is not None and catalog is None:
        raise ValueError("actual exposure requires the selected recipe catalog")
    source = folder / "course"
    data = base(folder)
    title = content(source / "cover.html.in")
    chapters = [content(source / f"{name}.html.in") for name in CHAPTERS]
    template = content(source / "book.html.in")
    scripts = [content(source / "reader.js")]
    styles = [content(source / "book.css")]
    if (catalog is None) != (seal is None):
        raise ValueError("provide a recipe catalog and its corresponding seal together")
    if catalog is not None:
        study = matched_catalog.read_export(catalog, seal)
        data["catalog"] = study
        data["files"]["sealed.json"] = seal
        data["files"]["grid.jsonl"] = study["decision"]["search"]["grid_sha256"]
        chapters.append(content(source / "catalog.html.in"))
        scripts.append(content(source / "catalog.js"))
        styles.append(content(source / "catalog.css"))
        title = title.replace(
            '<a href="#sources">', '<a href="#recipes">Explore recipes ↓</a><a href="#sources">'
        )
    if coverage is not None:
        import course_coverage

        data["exposure"] = course_coverage.load(
            folder, coverage, data["catalog"]["decision"], seal, data["files"]
        )
        chapters.append(content(source / "exposure.html.in"))
        scripts.append(content(source / "exposure.js"))
        styles.append(content(source / "exposure.css"))
        title = title.replace(
            '<a href="#sources">', '<a href="#reach">Check actual exposure ↓</a><a href="#sources">'
        )
    if outcomes is not None:
        import course_archive
        import course_gap

        measured = course_archive.load(outcomes, seal, study_digest)
        check_outcomes(data, measured)
        data["outcomes"] = measured
        data["hindsight"] = course_gap.analyze(
            (outcomes / "errors.csv").read_bytes(), measured["errors_sha256"]
        )
        data["files"]["matched-scores.json"] = study_digest
        data["files"]["errors.csv"] = measured["errors_sha256"]
        chapters.append(content(source / "outcomes.html.in"))
        scripts.append(content(source / "outcomes.js"))
        styles.append(content(source / "outcomes.css"))
        title = title.replace(
            '<a href="#lab">', '<a href="#outcome">See the decision ↓</a><a href="#lab">'
        ).replace(
            "<strong>The first decision</strong>",
            '<strong id="coverChoice">Decision after six mixtures</strong><p id="coverReason"></p>',
        )
    if followup is not None:
        import course_repeat

        grid = course_repeat.load_grid(followup, context_digest, data["catalog"])
        repeat = json.loads(course_repeat.verified(followup / "repeat-results.json", repeat_digest))
        data["repeat"] = course_repeat.load_pair(
            followup,
            context_digest,
            grid,
            repeat,
            data["outcomes"],
            study_digest,
            outcomes / "errors.csv",
        )
        data["files"]["context-replay.json"] = context_digest
        data["files"]["repeat-results.json"] = repeat_digest
        data["files"]["repeat-errors.csv"] = repeat["errors_sha256"]
        chapters.append(content(source / "repeat.html.in"))
        scripts.append(content(source / "repeat.js"))
        styles.append(content(source / "repeat.css"))
        title = title.replace(
            '<a href="#lab">', '<a href="#draw">Check the repeat ↓</a><a href="#lab">'
        )
    if histories is not None:
        import course_runs

        data["runs"] = course_runs.load(histories, data["files"], data.get("outcomes"))
        chapters.append(content(source / "runs.html.in"))
        scripts.append(content(source / "runs.js"))
        styles.append(content(source / "runs.css"))
    data["supply"] = course_supply.load(folder.parents[1] / "graph-supply", data["files"])
    chapters.extend(content(source / f"{name}.html.in") for name in ("generation", "throughput"))
    styles.append(content(source / "supply.css"))
    scripts.append(content(source / "supply.js"))
    title = title.replace(
        '<a href="#sources">', '<a href="#supply">Measure training speed ↓</a><a href="#sources">'
    )
    data["architecture"] = course_architecture.load(folder.parents[1] / "issue35", data["files"])
    for name in (
        "architecture",
        "architecture_decision",
        "architecture_watch",
        "architecture_next",
    ):
        chapters.append(content(source / f"{name}.html.in"))
        scripts.append(content(source / f"{name}.js"))
    styles.append(content(source / "architecture.css"))
    title = title.replace(
        '<a href="#sources">', '<a href="#arch-study">Compare layouts ↓</a><a href="#sources">'
    )
    chapters.append(content(source / "credits.html.in"))
    body = "\n".join([title, *chapters])
    replacements = {
        "__EVIDENCE__": inline(data),
        "__CSS__": "\n".join(styles),
        "__READER__": "\n".join(scripts),
        "__CONTENT__": body,
        "__BASELINE__": f"{fmean(r['macro'] for r in data['screen']['real']['10000']):.5f}",
        "__REFERENCE__": f"{data['controls']['released']['macro']:.5f}",
    }
    for key, value in replacements.items():
        if template.count(key) != 1:
            raise ValueError(f"unmatched reader field {key}")
        template = template.replace(key, value)
    return template + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path)
    ap.add_argument("--seal")
    ap.add_argument("--coverage", type=Path)
    ap.add_argument("--outcomes", type=Path)
    ap.add_argument("--histories", type=Path)
    ap.add_argument("--followup", type=Path)
    ap.add_argument("--context-digest")
    ap.add_argument("--repeat-digest")
    ap.add_argument("--study-digest")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = build(
        HERE,
        catalog=args.catalog,
        seal=args.seal,
        coverage=args.coverage,
        outcomes=args.outcomes,
        histories=args.histories,
        followup=args.followup,
        context_digest=args.context_digest,
        repeat_digest=args.repeat_digest,
        study_digest=args.study_digest,
    )
    with args.out.open("x", encoding="utf-8") as f:
        f.write(result)
    print(hashlib.sha256(result.encode()).hexdigest(), args.out)
