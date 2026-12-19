"""Build a self-contained, aggregate-only review of the transformer experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).parent
TASKS = ("binary", "multiclass", "regression")
LETTERS = ("a", "b")
POLICIES = ("2500", "binary", "categorical", "combined")


def scores(row):
    result = {"macro": row["macro"], **row["task"]}
    if row["tables"] != 48 or abs(fmean(result[t] for t in TASKS) - result["macro"]) > 1e-6:
        raise ValueError("unexpected task-balanced score")
    return result


def combined(items):
    return {k: sum(i[k] for i in items) for k in items[0]}


def pair(records, label):
    return [scores(records[label.format(x)]) for x in LETTERS]


def population(read, counts):
    source = read("category-origins-mixtures")
    short = source["exposures"]
    for key, c in zip(LETTERS, counts, strict=True):
        labels = short[key]["original"]
        if (
            short[key]["training_order"] != c["training_order"]
            or sum(labels.values()) != c["inputs"]["2500"]["features"]
            or labels["equal_category"] != c["inputs"]["2500"]["categorical_features"]
        ):
            raise ValueError("different source replay or training order")
    origin = combined([short[k]["original"] for k in LETTERS])
    mixtures = {}
    for name in ("10000", "native45", "history-nine"):
        rows = [source["windows"][name][k] for k in LETTERS]
        for key, row in zip(LETTERS, rows, strict=True):
            expected = read(f"mixture-plans-{key}")["schedules"][name]
            if (
                row["tables_with_unresolved_columns"]
                or row["tasks"] != expected["tasks"]
                or row["schedule_sha256"] != expected["schedule"]
                or sum(row["original"].values()) != expected["columns"]
            ):
                raise ValueError("different mixture coverage")
        totals = combined([row["original"] for row in rows])
        tasks = combined([row["tasks"] for row in rows])
        mixtures[name] = dict(
            tables=sum(tasks.values()),
            binary=tasks["binary"],
            features=sum(totals.values()),
            declared=totals["equal_category"],
            generated=totals["equal_category"] + totals["graph_category"],
        )
    fresh = read("graph-fresh")
    learned = read("graph-fresh-study")
    counts = fresh["accepted"]
    if (
        fresh["selection_sha256"] != learned["training"]
        or fresh["split"] != "synthetic training"
        or learned["split"] != "synthetic validation"
        or counts["tables"] != learned["tables"]
        or counts["tables"] * 4 != learned["training_views"]
        or sum(fresh["groups"][t]["tables"] for t in TASKS) != counts["tables"]
        or sum(fresh["groups"][f"quarters={i}"]["tables"] for i in range(4)) != counts["tables"]
    ):
        raise ValueError("different synthetic graph training set")
    return dict(
        original_categories=origin["graph_category"] + origin["equal_category"],
        mixtures=mixtures,
        fresh=dict(
            tables=counts["tables"],
            binary=fresh["groups"]["binary"]["tables"],
            features=counts["features"],
            declared=counts["categorical_features"],
            generated=counts["categorical_features"],
            above_32=counts["above_32"],
        ),
    )


def raw_scores(read, report, study):
    data = read("development-control")
    if (
        data["panel_sha256"] != study["panel_sha256"]
        or data["split"] != "development"
        or data["frozen_primary"] is not None
        or data["sources"]["10000"] != report["files"]["paper-v2-10000-real-10000.json"]
        or data["sources"]["released"] != study["reports"]["released"]
        or data["sources"]["controls"] != study["controls_sha256"]
    ):
        raise ValueError("different development control")
    result = {k: data["raw"][k] for k in ("paper-v2-10000-a", "paper-v2-10000-b", "released")}
    if any([v[k]["tables"] for k in TASKS] != [29, 7, 12] for v in result.values()):
        raise ValueError("different task counts")
    return result


def checked_effect(effect, control, alternative, *, adjusted):
    changes = {}
    for key in ("macro", *TASKS):
        if key == "macro":
            measured = effect["per_seed"]
            interval = (effect["bonferroni"] if adjusted else effect)["interval"]
        else:
            measured = effect["task"][key]
            interval = effect["task_intervals"][key]
        gains = [r[key] - b[key] for r, b in zip(alternative, control, strict=True)]
        if any(abs(x - y) > 2e-7 for x, y in zip(gains, measured, strict=True)):
            raise ValueError("different source predictions or seed order")
        changes[key] = dict(gain=fmean(measured), interval=interval, per_seed=measured)
    if abs(changes["macro"]["gain"] - effect["gain"]) > 2e-7:
        raise ValueError("different aggregate source effect")
    return changes


def comparison_inputs(read, files, effect, mix, binary, screen):
    condition = effect["conditions"][mix]
    label = "paper-v2-" + mix + "-{}"
    real = pair(condition["real"], label)
    synthetic = []
    for i, letter in enumerate(LETTERS):
        name = label.format(letter)
        run = read(name + "-learning-10000")
        pinned = effect["reports"][name]
        panel = condition["panel"][name]
        if (
            run["steps"] != 10000
            or run["seed"] != screen["seeds"][i]
            or files[name + "-learning-10000.json"] != pinned["training"]
            or pinned["10000"] != binary["reports"][name]
            or pinned["10000"] != screen["reports"][name]
            or pinned["5000"] != screen["reports"][name + "-step-5000"]
            or abs(real[i]["binary"] - binary["groups"]["all"]["scores"][mix]["skill"][i]) > 2e-7
            or abs(panel["macro"] - fmean(panel["task"][k] for k in TASKS)) > 2e-7
        ):
            raise ValueError("different training, binary or synthetic records")
        synthetic.append(dict(macro=panel["macro"], **panel["task"]))
    return real, synthetic


def source_comparison(read, report, study):
    screen = read("screen-mixtures")
    binary = read("binary-transfer-base")
    if (
        screen["split"] != "development"
        or screen["frozen_primary"] is not None
        or screen["panel_sha256"] != study["panel_sha256"]
        or screen["seeds"] != study["seeds"]
        or screen["control"] != "10000"
        or not all(screen["readiness"].values())
        or binary["split"] != "development"
        or binary["scale"] != "paper"
        or binary["panel_sha256"] != screen["panel_sha256"]
        or binary["reports"]["released"] != study["reports"]["released"]
        or screen["reports"]["released"] != study["reports"]["released"]
        or binary["groups"]["both"]["datasets"] != 11
        or binary["groups"]["all"]["datasets"] != 29
    ):
        raise ValueError("different source or binary comparison")
    real = {"10000": report["long"]["evaluations"][10000]}
    panel = {}
    effects = {}
    chosen = []
    anchor = None
    for mix in ("native45", "history-nine"):
        data = read("paper-" + mix + "-effect")
        if (
            data["candidate"] != mix
            or data["control"] != "10000"
            or data["split"] != "development"
            or data["frozen_primary"] is not None
            or data["development_sha256"] != screen["panel_sha256"]
            or data["seeds"] != study["seeds"]
            or data["scale"] != "paper"
            or not data["diagnostic_only"]
        ):
            raise ValueError("different source study")
        base = data["conditions"]["10000"]
        identity = (base, data["mechanisms_sha256"])
        if anchor is not None and anchor != identity:
            raise ValueError("different control or synthetic panel")
        anchor = identity
        for k in ("10000", mix):
            values, checks = comparison_inputs(read, report["files"], data, k, binary, screen)
            if k in real and real[k] != values:
                raise ValueError("different control results")
            real[k], panel[k] = values, checks
        effect = screen["effects"][mix]["10000"]
        paired = data["development_effects"]["10000"]
        if (
            any(effect[k] != value for k, value in paired.items())
            or effect["bonferroni"]["comparisons"] != 2
        ):
            raise ValueError("different source effect")
        effects[mix] = checked_effect(effect, real["10000"], real[mix], adjusted=True)
        passed = min(effect["per_seed"]) > 0 and effect["bonferroni"]["interval"][0] > 0
        if passed != effect["positive_both_and_adjusted"]:
            raise ValueError("different screen result")
        if passed:
            chosen.append(mix)
    return dict(real=real, panel=panel, effects=effects, chosen=chosen, binary=binary["groups"])


def read_panel(folder, report, stop):
    def read(name):
        path = folder / (name + ".json")
        payload = path.read_bytes()
        report["files"][path.name] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    base = read("paper-real-2500")
    release = read("released-path")
    if (
        release["official_sha256"] != base["reports"]["released"]
        or release["queries"] != 40837
        or base["split"] != "development"
        or base["frozen_primary"] is not None
        or base["seeds"] != [36701, 36702]
    ):
        raise ValueError("missing common reference or development panel")
    real = base["scores"]
    panel = base["panel_sha256"]
    report["controls"] = {k: scores(real[k]) for k in ("released", "tree", "linear", "knn")}
    report["controls"]["mapped"] = scores(release["scores"]["native"])
    report["inputs"] = {}
    counts = [read(f"treatments-{x}") for x in LETTERS]
    report["population"] = population(read, counts)
    for key in POLICIES:
        items = [c["inputs"][key] for c in counts]
        if any(c["tables"] != 10000 or sum(c[t] for t in TASKS) != 10000 for c in items):
            raise ValueError("unexpected training budget")
        report["inputs"][key] = combined(items)
    report["balance"] = read("imbalance")
    earlier = read("paper-learning-2500")
    initial = [scores(real[k]) for k in ("initial/paper-stage1-a100-200", "initial/paper-v2-896-b")]
    report["short"] = {
        "final": 2500,
        "evaluations": {
            0: initial,
            896: pair(real, "paper-v2-2500-{}-step-896"),
            2500: pair(real, "paper-v2-2500-{}"),
        },
        "curves": [earlier["runs"][f"paper-v2-2500-{x}"]["curve"] for x in LETTERS],
        "comparisons": base["comparisons"],
    }
    report["short"]["comparisons"]["gain_over_released"] = base["comparisons"]["gain_over_release"]
    report["short"]["readiness"] = read("readiness-2500")
    if (folder / "treatment-real.json").exists():
        data = read("treatment-real")
        if (
            panel != data["panel_sha256"]
            or data["reports"]["released"] != base["reports"]["released"]
            or any(
                data["reports"][k] != base["reports"][k]
                for k in ("paper-v2-2500-a", "paper-v2-2500-b")
            )
        ):
            raise ValueError("different treatment controls")
        report["treatments"] = {
            "scores": {k: pair(data["scores"], f"paper-v2-{k}-{{}}") for k in POLICIES},
            "effects": data["effects"],
        }
    if stop == 0:
        return
    study = read(f"paper-v2-10000-real-{stop}")
    if (
        study["panel_sha256"] != panel
        or study["steps"] != stop
        or study["reports"]["released"] != base["reports"]["released"]
        or study["controls_sha256"] != base["controls_sha256"]
        or study["seeds"] != base["seeds"]
    ):
        raise ValueError("inconsistent development comparison")
    runs = [read(f"paper-v2-10000-{x}-learning-{stop}") for x in LETTERS]
    for x, seed, run in zip(LETTERS, study["seeds"], runs, strict=True):
        if (
            run["initial"] != earlier["runs"][f"paper-v2-2500-{x}"]["initial"]
            or run["balanced_validation_sha256"] != earlier["balanced_validation_sha256"]
            or run["steps"] != stop
            or run["seed"] != seed
        ):
            raise ValueError("inconsistent training identity")
    observations = {0: initial}
    for step in range(2500, stop + 1, 2500):
        label = "paper-v2-10000-{}" + (f"-step-{step}" if step < 10000 else "")
        observations[step] = pair(study["scores"], label)
    report["long"] = {
        "final": stop,
        "evaluations": observations,
        "curves": [run["curve"] for run in runs],
        "comparisons": study["comparisons"],
    }
    if stop == 10000 and (folder / "readiness-10000.json").exists():
        report["long"]["readiness"] = read("readiness-10000")
        report["raw"] = raw_scores(read, report, study)
        if (folder / "screen-mixtures.json").exists():
            report["screen"] = source_comparison(read, report, study)


def build(folder, stop, out):
    report = {"files": {}}
    read_panel(folder, report, stop)
    payload = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "review_model.html.in").read_text()
    if template.count("__RESULTS__") != 1 or template.count("__AUDITS__") != 1:
        raise ValueError("expected one report location")
    template = template.replace("__AUDITS__", (HERE / "review_inputs.js").read_text())
    with out.open("x") as stream:
        stream.write(template.replace("__RESULTS__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE)
    parser.add_argument("--stop", type=int, choices=(0, 2500, 5000, 7500, 10000), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.evidence, args.stop, args.out)
