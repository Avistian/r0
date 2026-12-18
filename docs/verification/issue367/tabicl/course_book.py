"""Build the offline course reader from checked, aggregate experiment records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import review_model

HERE = Path(__file__).resolve().parent
TASKS = ("binary", "multiclass", "regression")
CHAPTERS = ("start", "model", "training", "screen", "credits")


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


def base(directory):
    data = {"files": {}}
    review_model.read_panel(directory, data, 10000)
    lesson_file = directory / "lesson-v2-10000-a.json"
    lesson = read(lesson_file)
    data["files"][lesson_file.name] = hashlib.sha256(lesson_file.read_bytes()).hexdigest()
    run = read(directory / "paper-v2-10000-a-learning-10000.json")
    check(lesson, run["reservations"][-1]["fingerprint"])
    data["lesson"] = lesson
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


def build(folder):
    source = folder / "course"
    data = base(folder)
    title = content(source / "cover.html.in")
    chapters = [content(source / f"{name}.html.in") for name in CHAPTERS]
    body = "\n".join([title, *chapters])
    template = content(source / "book.html.in")
    replacements = {
        "__EVIDENCE__": inline(data),
        "__CSS__": content(source / "book.css"),
        "__READER__": content(source / "reader.js"),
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
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = build(HERE)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(result)
    print(hashlib.sha256(result.encode()).hexdigest(), args.out)
